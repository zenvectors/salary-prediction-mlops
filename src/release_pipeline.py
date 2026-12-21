"""Offline eval and guarded release of an already trained model."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = 'salary_prediction_model'
EXPERIMENT = 'salary_prediction'
MIN_IMPROVEMENT = 0.10
EVAL_FILE = ROOT / 'eval' / 'cases.jsonl'
ARTIFACTS = ROOT / 'artifacts'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    tmp.replace(path)


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, stderr=subprocess.DEVNULL,
            text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'not_committed'


def get_mlflow():
    import mlflow

    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    return mlflow


def prepare(folder, candidate):
    """Freeze input data, artifact identities and the candidate version."""
    if candidate != 'baseline' and not (candidate.isdigit() and int(candidate) > 0):
        raise ValueError('Candidate must be a positive registry version or baseline')

    folder.mkdir(parents=True, exist_ok=True)
    data_hash = sha256(EVAL_FILE)
    manifest_path = folder / 'manifest.json'

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (manifest['candidate'] != candidate or manifest['eval_sha256'] != data_hash
                or sha256(folder / 'cases.jsonl') != data_hash):
            raise ValueError('Existing run has different inputs. Use a new run directory.')
        print('Prepare: same frozen input; reusing existing manifest')
        return

    cases = [json.loads(line) for line in EVAL_FILE.read_text(encoding='utf-8').splitlines()
             if line.strip()]
    ids = [case['id'] for case in cases]
    if not 8 <= len(cases) <= 20 or len(set(ids)) != len(ids):
        raise ValueError('Eval must contain 8-20 cases with unique IDs')
    for case in cases:
        if case['expected']['status'] == 200:
            salary = float(case['expected']['salary'])
            if not math.isfinite(salary) or salary <= 0:
                raise ValueError('Invalid expected salary')
        elif case['expected']['status'] != 422:
            raise ValueError('Unknown expected status')

    if candidate == 'baseline':
        source_run_id = None
    else:
        mlflow = get_mlflow()
        version = mlflow.MlflowClient().get_model_version(MODEL_NAME, candidate)
        source_run_id = version.run_id
        if not source_run_id:
            raise ValueError('Registry version has no linked training run')

    shutil.copyfile(EVAL_FILE, folder / 'cases.jsonl')
    manifest = {
        'candidate': candidate,
        'training_run_id': source_run_id,
        'eval_sha256': data_hash,
        'case_count': len(cases),
        'baseline_sha256': sha256(ARTIFACTS / 'dummy_model.joblib'),
        'baseline_preprocessor_sha256': sha256(ARTIFACTS / 'preprocessor.joblib'),
        'min_improvement': MIN_IMPROVEMENT,
        'git_commit': git_commit(),
        'python_version': platform.python_version(),
        'schema_sha256': sha256(ROOT / 'src' / 'schema.py'),
        'pipeline_sha256': sha256(Path(__file__)),
        'seed': 42,
    }
    write_json(manifest_path, manifest)
    print('Prepare: frozen', len(cases), 'cases; eval SHA-256:', data_hash)


def make_matrix(rows, preprocessor):
    """Apply the same numeric conversion and saved transformer as predict.py."""
    import pandas as pd

    df = pd.DataFrame(rows)[preprocessor.feature_names_in_]
    for column in ['company_size', 'employee_count', 'follower_count', 'benefits_count']:
        df[column] = pd.to_numeric(df[column]).astype(float)
    return preprocessor.transform(df)


def regression_metrics(y_true, y_pred):
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    values = {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'R2': float(r2_score(y_true, y_pred)),
    }
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Non-finite evaluation metric')
    return values


def evaluate(folder):
    """Run real predictions for both models on identical frozen eval cases."""
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    import scipy
    from pydantic import ValidationError
    from src.schema import Vacancy

    manifest = read_json(folder / 'manifest.json')
    if sha256(folder / 'cases.jsonl') != manifest['eval_sha256']:
        raise ValueError('Frozen eval changed')
    if sha256(ARTIFACTS / 'dummy_model.joblib') != manifest['baseline_sha256']:
        raise ValueError('Baseline changed')
    if sha256(ARTIFACTS / 'preprocessor.joblib') != manifest['baseline_preprocessor_sha256']:
        raise ValueError('Local preprocessor changed')
    if sha256(ROOT / 'src' / 'schema.py') != manifest['schema_sha256']:
        raise ValueError('Validation schema changed')
    if sha256(Path(__file__)) != manifest['pipeline_sha256']:
        raise ValueError('Pipeline code changed; start a new run')

    result_path = folder / 'evaluation.json'
    if result_path.exists():
        print('Evaluate: reusing existing result')
        return

    cases = [json.loads(line) for line in (folder / 'cases.jsonl').read_text(
        encoding='utf-8').splitlines() if line.strip()]
    valid_cases = []
    rows = []
    invalid_results = []

    for case in cases:
        try:
            vacancy = Vacancy.model_validate(case['input'])
            status = 200
        except ValidationError:
            vacancy = None
            status = 422

        expected_status = case['expected']['status']
        if status != expected_status:
            raise ValueError(f"Unexpected validation result: {case['id']}, got {status}")
        if status == 200:
            valid_cases.append(case)
            rows.append(vacancy.model_dump())
        else:
            invalid_results.append({
                'id': case['id'],
                'category': case['category'],
                'expected_status': expected_status,
                'actual_status': status,
            })

    if not invalid_results or len(valid_cases) < 2:
        raise ValueError('Eval must include valid and invalid cases')

    truth = np.array([float(case['expected']['salary']) for case in valid_cases])
    baseline_model = joblib.load(ARTIFACTS / 'dummy_model.joblib')
    baseline_preprocessor = joblib.load(ARTIFACTS / 'preprocessor.joblib')
    baseline_pred = np.asarray(baseline_model.predict(make_matrix(rows, baseline_preprocessor)))

    mlflow = get_mlflow()
    if manifest['candidate'] == 'baseline':
        # Negative control: a candidate that is no better than the baseline.
        candidate_pred = baseline_pred.copy()
        candidate_params = baseline_model.get_params()
        candidate_preprocessor_hash = manifest['baseline_preprocessor_sha256']
    else:
        import mlflow.catboost as catboost_flavor

        version = manifest['candidate']
        registry_model = mlflow.MlflowClient().get_model_version(MODEL_NAME, version)
        if registry_model.run_id != manifest['training_run_id']:
            raise ValueError('Registry version no longer matches prepared training run')
        model = catboost_flavor.load_model(f'models:/{MODEL_NAME}/{version}')
        preprocessor_file = mlflow.artifacts.download_artifacts(
            run_id=manifest['training_run_id'], artifact_path='preprocessor.joblib'
        )
        candidate_preprocessor_hash = sha256(preprocessor_file)
        preprocessor = joblib.load(preprocessor_file)
        candidate_pred = np.asarray(model.predict(make_matrix(rows, preprocessor)))
        candidate_params = model.get_params()

    baseline_metrics = regression_metrics(truth, baseline_pred)
    candidate_metrics = regression_metrics(truth, candidate_pred)
    predictions = []
    for case, actual, base, pred in zip(valid_cases, truth, baseline_pred, candidate_pred):
        predictions.append({
            'id': case['id'],
            'category': case['category'],
            'actual_salary': float(actual),
            'baseline_prediction': float(base),
            'candidate_prediction': float(pred),
            'baseline_absolute_error': float(abs(actual - base)),
            'candidate_absolute_error': float(abs(actual - pred)),
        })

    pd.DataFrame(predictions).to_csv(folder / 'predictions.csv', index=False)

    mlflow.set_experiment(EXPERIMENT)
    common_tags = {
        'eval_sha256': manifest['eval_sha256'],
        'git_commit': manifest['git_commit'],
        'schema_sha256': manifest['schema_sha256'],
        'pipeline_sha256': manifest['pipeline_sha256'],
        'stage': 'release_evaluation',
        'python_version': manifest['python_version'],
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
        'sklearn_version': sklearn.__version__,
        'scipy_version': scipy.__version__,
        'mlflow_version': mlflow.__version__,
    }

    runs = {}
    for role, metrics, params, preprocessor_hash in [
        ('baseline', baseline_metrics, baseline_model.get_params(),
         manifest['baseline_preprocessor_sha256']),
        ('candidate', candidate_metrics, candidate_params, candidate_preprocessor_hash),
    ]:
        with mlflow.start_run(run_name=f'release_{role}_{manifest["candidate"]}') as run:
            runs[role] = run.info.run_id
            mlflow.set_tags({**common_tags, 'role': role, 'preprocessor_sha256': preprocessor_hash})
            if role == 'candidate':
                mlflow.set_tag('candidate_version', manifest['candidate'])
                if manifest['training_run_id']:
                    mlflow.set_tag('training_run_id', manifest['training_run_id'])
            else:
                mlflow.set_tag('model_sha256', manifest['baseline_sha256'])
            mlflow.log_params(params)
            mlflow.log_param('eval_seed', manifest['seed'])
            mlflow.log_param('eval_case_count', len(valid_cases))
            mlflow.log_param('min_improvement', manifest['min_improvement'])
            mlflow.log_metrics(metrics)
            mlflow.log_metric('invalid_cases_rejected', len(invalid_results))
            mlflow.log_artifact(str(folder / 'predictions.csv'))
            mlflow.log_dict({'cases': invalid_results}, 'invalid_cases.json')
            mlflow.log_artifact(str(folder / 'manifest.json'))

    report = {
        'candidate': manifest['candidate'],
        'training_run_id': manifest['training_run_id'],
        'eval_sha256': manifest['eval_sha256'],
        'baseline': baseline_metrics,
        'candidate_metrics': candidate_metrics,
        'baseline_eval_run_id': runs['baseline'],
        'candidate_eval_run_id': runs['candidate'],
        'candidate_preprocessor_sha256': candidate_preprocessor_hash,
        'valid_cases': len(valid_cases),
        'invalid_cases': invalid_results,
    }
    write_json(result_path, report)
    print('Baseline MAE:', round(baseline_metrics['MAE'], 2))
    print('Candidate MAE:', round(candidate_metrics['MAE'], 2))
    print('Evaluate: completed', len(valid_cases), 'predictions')


def check_gate(baseline_mae, candidate_mae, min_improvement=MIN_IMPROVEMENT):
    if (not all(math.isfinite(x) for x in (baseline_mae, candidate_mae, min_improvement))
            or baseline_mae <= 0 or candidate_mae < 0 or not 0 <= min_improvement <= 1):
        raise ValueError('Invalid quality metrics or threshold')
    improvement = (baseline_mae - candidate_mae) / baseline_mae
    return improvement >= min_improvement, improvement


def validation_result(folder):
    manifest = read_json(folder / 'manifest.json')
    evaluation = read_json(folder / 'evaluation.json')
    if (evaluation['candidate'] != manifest['candidate']
            or evaluation['training_run_id'] != manifest['training_run_id']
            or evaluation['eval_sha256'] != manifest['eval_sha256']):
        raise ValueError('Evaluation does not match prepared candidate')
    if sha256(folder / 'cases.jsonl') != manifest['eval_sha256']:
        raise ValueError('Frozen eval changed')
    passed, improvement = check_gate(
        evaluation['baseline']['MAE'], evaluation['candidate_metrics']['MAE'],
        manifest['min_improvement']
    )
    rejected = all(case['actual_status'] == 422 and case['expected_status'] == 422
                   for case in evaluation['invalid_cases'])
    passed = passed and rejected and bool(evaluation['invalid_cases'])
    return {
        'candidate': manifest['candidate'],
        'eval_sha256': manifest['eval_sha256'],
        'evaluation_sha256': sha256(folder / 'evaluation.json'),
        'min_improvement': manifest['min_improvement'],
        'improvement': improvement,
        'passed': passed,
    }


def validate(folder):
    decision = validation_result(folder)
    write_json(folder / 'validation.json', decision)
    print(f"MAE improvement: {decision['improvement']:.2%}")
    print(f"Minimum threshold: {decision['min_improvement']:.2%}")
    print('Quality Gate passed' if decision['passed'] else 'Quality Gate blocked')
    if not decision['passed']:
        raise SystemExit(1)


def publish(folder):
    manifest = read_json(folder / 'manifest.json')
    decision = read_json(folder / 'validation.json')
    if decision != validation_result(folder) or not decision['passed']:
        raise SystemExit('Publish blocked: no successful validation')
    version = manifest['candidate']
    if version == 'baseline':
        raise SystemExit('Publish blocked: control baseline is not a deployable registry version')

    release_file = folder / 'release.json'
    if release_file.exists():
        print('Publish: existing release receipt; no repeated alias change')
        return

    mlflow = get_mlflow()
    client = mlflow.MlflowClient()
    registry_version = client.get_model_version(MODEL_NAME, version)
    if registry_version.run_id != manifest['training_run_id']:
        raise ValueError('Registry version changed after validation')
    evaluation = read_json(folder / 'evaluation.json')
    try:
        previous = client.get_model_version_by_alias(MODEL_NAME, 'champion').version
    except mlflow.exceptions.MlflowException as exc:
        if exc.error_code != 'RESOURCE_DOES_NOT_EXIST':
            raise
        previous = None

    client.set_model_version_tag(MODEL_NAME, version, 'release_eval_run_id',
                                 evaluation['candidate_eval_run_id'])
    client.set_model_version_tag(MODEL_NAME, version, 'eval_sha256', manifest['eval_sha256'])
    client.set_registered_model_alias(MODEL_NAME, 'champion', version)
    actual = client.get_model_version_by_alias(MODEL_NAME, 'champion').version
    if str(actual) != version:
        raise RuntimeError('Alias verification failed')

    write_json(release_file, {
        'model': MODEL_NAME, 'version': version, 'previous_version': previous,
        'training_run_id': manifest['training_run_id'],
        'eval_run_id': evaluation['candidate_eval_run_id'],
        'eval_sha256': manifest['eval_sha256'],
        'quality_gate': 'passed',
    })
    print(f'Published model version {version}; previous champion: {previous}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['prepare', 'evaluate', 'validate', 'publish', 'all'])
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--candidate', default='1', help='Registry version or baseline')
    args = parser.parse_args()
    folder = Path(args.run_dir)
    if not folder.is_absolute():
        folder = ROOT / folder

    if args.step in ('prepare', 'all'):
        prepare(folder, args.candidate)
    if args.step in ('evaluate', 'all'):
        evaluate(folder)
    if args.step in ('validate', 'all'):
        validate(folder)
    if args.step in ('publish', 'all'):
        publish(folder)


if __name__ == '__main__':
    main()

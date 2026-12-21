import pandas as pd

MIN_IMPROVEMENT = 0.1


def quality_gate():
    metrics = pd.read_csv(
        'artifacts/validation_results.csv',
        index_col=0
    )

    baseline_mae = metrics.loc['DummyRegressor', 'MAE']
    candidate_mae = metrics.loc['CatBoost (depth=8)', 'MAE']

    improvement = (baseline_mae - candidate_mae) / baseline_mae

    print(f'Baseline MAE: {baseline_mae:.2f}')
    print(f'Candidate MAE: {candidate_mae:.2f}')
    print(f'Improvement: {improvement:.2%}')

    return improvement >= MIN_IMPROVEMENT


if __name__ == '__main__':
    if quality_gate():
        print('Quality Gate passed')
    else:
        raise SystemExit('Quality Gate failed')
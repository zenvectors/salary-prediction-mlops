from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id='salary_pipeline',
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={'retries': 0},
    tags=['salary', 'mlops'],
) as dag:
    env = {
        'RUN_DIR': 'pipeline_runs/airflow_{{ dag_run.id }}',
        'CANDIDATE': '{{ dag_run.conf.get("candidate", "1") }}',
    }

    prepare = BashOperator(
        task_id='prepare',
        bash_command='cd /opt/airflow/project && python -m src.release_pipeline prepare --run-dir "$RUN_DIR" --candidate "$CANDIDATE"',
        env=env,
        append_env=True,
    )

    evaluate = BashOperator(
        task_id='evaluate',
        bash_command='cd /opt/airflow/project && python -m src.release_pipeline evaluate --run-dir "$RUN_DIR"',
        env=env,
        append_env=True,
    )

    validate = BashOperator(
        task_id='validate',
        bash_command='cd /opt/airflow/project && python -m src.release_pipeline validate --run-dir "$RUN_DIR"',
        env=env,
        append_env=True,
    )

    publish = BashOperator(
        task_id='publish',
        bash_command='cd /opt/airflow/project && python -m src.release_pipeline publish --run-dir "$RUN_DIR"',
        env=env,
        append_env=True,
    )

    prepare >> evaluate >> validate >> publish

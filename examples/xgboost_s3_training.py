"""Submit a portable XGBoost run to an existing Ray Jobs endpoint.

Install the official algorithm package on the cluster and place an XGBoost
execution JSON at the indicated cluster-visible path. Configure S3 credentials
through the worker environment or its IAM role.
"""

from tributo import TributoClient


def main() -> None:
    client = TributoClient("http://127.0.0.1:8265")
    job_id = client.submit(
        entrypoint=(
            "python -m tributo.cli algo run --config /workspace/xgboost-execution.json"
        )
    )
    print(f"Job submitted: {job_id}")


if __name__ == "__main__":
    main()

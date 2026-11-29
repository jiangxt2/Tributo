"""Submit Bundle-backed batch inference through Ray Jobs."""

from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    TensorInputBinding,
    TensorOutputBinding,
    submit_inference_request,
)


def main() -> None:
    request = InferenceRequest(
        model=BundleModelReference(uri="s3://your-bucket/models/bundle"),
        input=IngestionRequest(
            source=ParquetSourceConfig(path="s3://your-bucket/input/*.parquet"),
            engine="ray",
        ),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="float_input",
                    columns=("feature_0", "feature_1"),
                    dtype="float32",
                ),
            ),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="label", column="prediction", semantic="label"
                ),
            ),
        ),
        result_sink=ParquetResultSinkRequest(uri="s3://your-bucket/output"),
    )
    job_id = submit_inference_request(request, dashboard_url="http://127.0.0.1:8265")
    print(f"Job submitted: {job_id}")


if __name__ == "__main__":
    main()

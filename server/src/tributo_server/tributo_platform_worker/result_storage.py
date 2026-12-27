"""Read and commit a prediction attempt by exact member name."""

import hashlib
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryFile
from urllib.parse import urlsplit

from botocore.exceptions import BotoCoreError, ClientError

from .destinations import S3Destination, _client

Directory = Path | S3Destination


def location(uri: str, profile: str | None) -> Directory:
    if uri.startswith("s3://"):
        url = urlsplit(uri)
        return S3Destination(
            bucket=url.netloc, prefix=url.path.strip("/"), storage_profile=profile
        )
    return Path(uri)


def uri(directory: Directory) -> str:
    return (
        directory.uri.rstrip("/")
        if isinstance(directory, S3Destination)
        else str(directory)
    )


@contextmanager
def reader(directory: Directory, name: str, limit: int | None = None, *, progress=None):
    if isinstance(directory, Path):
        path = directory / name
        if directory.is_symlink() or path.is_symlink():
            raise ValueError("Unexpected prediction symlink.")
        with path.open("rb") as stream:
            yield stream
        return
    try:
        with closing(_client(directory)) as client:
            obj = client.get_object(
                Bucket=directory.bucket, Key=directory.prefix + "/" + name
            )
            with closing(obj["Body"]) as body, TemporaryFile() as stream:
                if limit and obj["ContentLength"] > limit:
                    raise ValueError("Prediction metadata is too large.")
                for chunk in body.iter_chunks(1024 * 1024):
                    if progress:
                        progress()
                    stream.write(chunk)
                if stream.tell() != obj["ContentLength"]:
                    raise ValueError("Incomplete prediction object.")
                stream.seek(0)
                yield stream
    except ClientError as error:
        if error.response["Error"]["Code"] in {"NoSuchKey", "404"}:
            raise FileNotFoundError(name) from None
        raise OSError("Prediction storage request failed.") from None
    except BotoCoreError:
        raise OSError("Prediction storage is unavailable.") from None


def metadata(directory: Directory, name: str, limit: int = 16 << 20) -> bytes:
    with reader(directory, name, limit) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Prediction metadata is too large.")
    return data


def put(directory: S3Destination, name: str, stream):
    stream.seek(0)
    with closing(_client(directory)) as client:
        client.put_object(
            Bucket=directory.bucket,
            Key=directory.prefix + "/" + name,
            Body=stream,
            IfNoneMatch="*",
        )


def check_content(stream, fragment, progress=None):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        if progress:
            progress()
        digest.update(chunk)
    if digest.hexdigest() != fragment.sha256:
        raise ValueError("A prediction fragment changed.")
    stream.seek(0)


def verify(directory: Directory, fragment, progress=None) -> None:
    if progress:
        progress()
    with reader(directory, fragment.name, progress=progress) as stream:
        check_content(stream, fragment, progress)

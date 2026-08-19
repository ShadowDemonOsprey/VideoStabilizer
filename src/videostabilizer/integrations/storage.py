from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, AsyncIterator, BinaryIO, List
from urllib.parse import urlparse

import aioboto3
import aiohttp
from google.cloud import storage as gcs
from azure.storage.blob.aio import BlobServiceClient

from videostabilizer.config.settings import settings
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class StorageObject:
    key: str
    size: int
    etag: str
    last_modified: float
    content_type: str
    metadata: dict


class StorageBackend(ABC):
    """Abstract storage backend"""
    
    @abstractmethod
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        pass
    
    @abstractmethod
    async def download(self, key: str, file_path: Path) -> None:
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        pass
    
    @abstractmethod
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        pass
    
    @abstractmethod
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        pass
    
    @abstractmethod
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        pass


class LocalStorage(StorageBackend):
    """Local filesystem storage"""
    
    def __init__(self, base_path: Path):
        self.base_path = base_path
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def _resolve_path(self, key: str) -> Path:
        # Sanitize key to prevent directory traversal
        safe_key = key.lstrip("/").replace("..", "")
        return self.base_path / safe_key
    
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        dest = self._resolve_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        
        # Copy file
        import shutil
        shutil.copy2(file_path, dest)
        
        stat = dest.stat()
        return StorageObject(
            key=key,
            size=stat.st_size,
            etag=f'"{stat.st_mtime}"',
            last_modified=stat.st_mtime,
            content_type="application/octet-stream",
            metadata={},
        )
    
    async def download(self, key: str, file_path: Path) -> None:
        src = self._resolve_path(key)
        if not src.exists():
            raise FileNotFoundError(f"Object not found: {key}")
        
        file_path.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(src, file_path)
    
    async def delete(self, key: str) -> bool:
        path = self._resolve_path(key)
        if path.exists():
            path.unlink()
            return True
        return False
    
    async def exists(self, key: str) -> bool:
        return self._resolve_path(key).exists()
    
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        # For local, return file:// URL
        path = self._resolve_path(key)
        return path.as_uri()
    
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        base = self._resolve_path(prefix)
        if base.is_file():
            base = base.parent
        
        for path in base.rglob("*"):
            if path.is_file():
                rel = path.relative_to(self.base_path)
                stat = path.stat()
                yield StorageObject(
                    key=str(rel),
                    size=stat.st_size,
                    etag=f'"{stat.st_mtime}"',
                    last_modified=stat.st_mtime,
                    content_type="application/octet-stream",
                    metadata={},
                )
    
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        path = self._resolve_path(key)
        if not path.exists():
            return None
        stat = path.stat()
        return StorageObject(
            key=key,
            size=stat.st_size,
            etag=f'"{stat.st_mtime}"',
            last_modified=stat.st_mtime,
            content_type="application/octet-stream",
            metadata={},
        )


class S3Storage(StorageBackend):
    """AWS S3 / MinIO / S3-compatible storage"""
    
    def __init__(
        self,
        bucket: str,
        region: str = "us-east-1",
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
    ):
        self.bucket = bucket
        self.region = region
        self.endpoint_url = endpoint_url
        self.access_key = access_key
        self.secret_key = secret_key
        self._session: Optional[aioboto3.Session] = None
    
    @property
    def session(self) -> aioboto3.Session:
        if self._session is None:
            self._session = aioboto3.Session(
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region,
            )
        return self._session
    
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        async with self.session.client(
            "s3",
            endpoint_url=self.endpoint_url,
        ) as s3:
            await s3.upload_file(
                str(file_path),
                self.bucket,
                key,
                ExtraArgs=kwargs.get("extra_args", {}),
            )
            
            # Get object info
            response = await s3.head_object(Bucket=self.bucket, Key=key)
            return StorageObject(
                key=key,
                size=response["ContentLength"],
                etag=response["ETag"],
                last_modified=response["LastModified"].timestamp(),
                content_type=response.get("ContentType", "application/octet-stream"),
                metadata=response.get("Metadata", {}),
            )
    
    async def download(self, key: str, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            await s3.download_file(self.bucket, key, str(file_path))
    
    async def delete(self, key: str) -> bool:
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            try:
                await s3.delete_object(Bucket=self.bucket, Key=key)
                return True
            except Exception:
                return False
    
    async def exists(self, key: str) -> bool:
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            try:
                await s3.head_object(Bucket=self.bucket, Key=key)
                return True
            except Exception:
                return False
    
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            url = await s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expires_in,
            )
            return url
    
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            paginator = s3.get_paginator("list_objects_v2")
            async for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    yield StorageObject(
                        key=obj["Key"],
                        size=obj["Size"],
                        etag=obj["ETag"],
                        last_modified=obj["LastModified"].timestamp(),
                        content_type="application/octet-stream",
                        metadata={},
                    )
    
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        async with self.session.client("s3", endpoint_url=self.endpoint_url) as s3:
            try:
                response = await s3.head_object(Bucket=self.bucket, Key=key)
                return StorageObject(
                    key=key,
                    size=response["ContentLength"],
                    etag=response["ETag"],
                    last_modified=response["LastModified"].timestamp(),
                    content_type=response.get("ContentType", "application/octet-stream"),
                    metadata=response.get("Metadata", {}),
                )
            except Exception:
                return None


class GCSStorage(StorageBackend):
    """Google Cloud Storage"""
    
    def __init__(self, bucket: str, credentials_path: Optional[str] = None):
        self.bucket_name = bucket
        if credentials_path:
            self.client = gcs.Client.from_service_account_json(credentials_path)
        else:
            self.client = gcs.Client()
        self.bucket = self.client.bucket(bucket)
    
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        blob = self.bucket.blob(key)
        await asyncio.to_thread(blob.upload_from_filename, str(file_path))
        await asyncio.to_thread(blob.reload)
        return StorageObject(
            key=key,
            size=blob.size,
            etag=blob.etag,
            last_modified=blob.updated.timestamp() if blob.updated else 0,
            content_type=blob.content_type or "application/octet-stream",
            metadata=blob.metadata or {},
        )
    
    async def download(self, key: str, file_path: Path) -> None:
        blob = self.bucket.blob(key)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(blob.download_to_filename, str(file_path))
    
    async def delete(self, key: str) -> bool:
        blob = self.bucket.blob(key)
        try:
            await asyncio.to_thread(blob.delete)
            return True
        except Exception:
            return False
    
    async def exists(self, key: str) -> bool:
        blob = self.bucket.blob(key)
        return await asyncio.to_thread(blob.exists)
    
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        blob = self.bucket.blob(key)
        return await asyncio.to_thread(
            blob.generate_signed_url,
            expiration=expires_in,
            method="GET",
        )
    
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        blobs = await asyncio.to_thread(list, self.bucket.list_blobs(prefix=prefix))
        for blob in blobs:
            yield StorageObject(
                key=blob.name,
                size=blob.size,
                etag=blob.etag,
                last_modified=blob.updated.timestamp() if blob.updated else 0,
                content_type=blob.content_type or "application/octet-stream",
                metadata=blob.metadata or {},
            )
    
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        blob = self.bucket.blob(key)
        exists = await asyncio.to_thread(blob.exists)
        if not exists:
            return None
        await asyncio.to_thread(blob.reload)
        return StorageObject(
            key=key,
            size=blob.size,
            etag=blob.etag,
            last_modified=blob.updated.timestamp() if blob.updated else 0,
            content_type=blob.content_type or "application/octet-stream",
            metadata=blob.metadata or {},
        )


class AzureBlobStorage(StorageBackend):
    """Azure Blob Storage"""
    
    def __init__(self, connection_string: str, container: str):
        self.connection_string = connection_string
        self.container_name = container
        self._service_client: Optional[BlobServiceClient] = None
    
    @property
    def service_client(self) -> BlobServiceClient:
        if self._service_client is None:
            self._service_client = BlobServiceClient.from_connection_string(
                self.connection_string
            )
        return self._service_client
    
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        container = self.service_client.get_container_client(self.container_name)
        blob = container.get_blob_client(key)
        
        with open(file_path, "rb") as f:
            await blob.upload_blob(f, overwrite=True)
        
        props = await blob.get_blob_properties()
        return StorageObject(
            key=key,
            size=props.size,
            etag=props.etag.strip('"'),
            last_modified=props.last_modified.timestamp() if props.last_modified else 0,
            content_type=props.content_settings.content_type or "application/octet-stream",
            metadata=props.metadata or {},
        )
    
    async def download(self, key: str, file_path: Path) -> None:
        container = self.service_client.get_container_client(self.container_name)
        blob = container.get_blob_client(key)
        
        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = await blob.download_blob()
        await asyncio.to_thread(data.readinto, open(file_path, "wb"))
    
    async def delete(self, key: str) -> bool:
        container = self.service_client.get_container_client(self.container_name)
        blob = container.get_blob_client(key)
        try:
            await blob.delete_blob()
            return True
        except Exception:
            return False
    
    async def exists(self, key: str) -> bool:
        container = self.service_client.get_container_client(self.container_name)
        blob = container.get_blob_client(key)
        return await blob.exists()
    
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        from azure.storage.blob import generate_blob_sas, BlobSasPermissions
        from datetime import datetime, timedelta
        
        sas_token = generate_blob_sas(
            account_name=self.service_client.account_name,
            container_name=self.container_name,
            blob_name=key,
            account_key=self.service_client.credential.account_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.utcnow() + timedelta(seconds=expires_in),
        )
        return f"https://{self.service_client.account_name}.blob.core.windows.net/{self.container_name}/{key}?{sas_token}"
    
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        container = self.service_client.get_container_client(self.container_name)
        async for blob in container.list_blobs(name_starts_with=prefix):
            yield StorageObject(
                key=blob.name,
                size=blob.size,
                etag=blob.etag.strip('"'),
                last_modified=blob.last_modified.timestamp() if blob.last_modified else 0,
                content_type=blob.content_settings.content_type or "application/octet-stream",
                metadata=blob.metadata or {},
            )
    
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        container = self.service_client.get_container_client(self.container_name)
        blob = container.get_blob_client(key)
        try:
            props = await blob.get_blob_properties()
            return StorageObject(
                key=key,
                size=props.size,
                etag=props.etag.strip('"'),
                last_modified=props.last_modified.timestamp() if props.last_modified else 0,
                content_type=props.content_settings.content_type or "application/octet-stream",
                metadata=props.metadata or {},
            )
        except Exception:
            return None


class HTTPStorage(StorageBackend):
    """HTTP/HTTPS storage (for downloading from URLs)"""
    
    def __init__(self, base_url: str = "", timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
    
    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            )
        return self._session
    
    async def upload(self, key: str, file_path: Path, **kwargs) -> StorageObject:
        raise NotImplementedError("HTTP storage is read-only")
    
    async def download(self, key: str, file_path: Path) -> None:
        url = key if key.startswith("http") else f"{self.base_url}/{key.lstrip('/')}"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        async with self.session.get(url) as resp:
            resp.raise_for_status()
            with open(file_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(8192):
                    f.write(chunk)
    
    async def delete(self, key: str) -> bool:
        raise NotImplementedError("HTTP storage is read-only")
    
    async def exists(self, key: str) -> bool:
        url = key if key.startswith("http") else f"{self.base_url}/{key.lstrip('/')}"
        try:
            async with self.session.head(url) as resp:
                return resp.status == 200
        except Exception:
            return False
    
    async def get_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        return key if key.startswith("http") else f"{self.base_url}/{key.lstrip('/')}"
    
    async def list_objects(self, prefix: str = "") -> AsyncIterator[StorageObject]:
        raise NotImplementedError("HTTP storage doesn't support listing")
    
    async def get_object_info(self, key: str) -> Optional[StorageObject]:
        url = key if key.startswith("http") else f"{self.base_url}/{key.lstrip('/')}"
        try:
            async with self.session.head(url) as resp:
                if resp.status != 200:
                    return None
                return StorageObject(
                    key=key,
                    size=int(resp.headers.get("Content-Length", 0)),
                    etag=resp.headers.get("ETag", ""),
                    last_modified=0,
                    content_type=resp.headers.get("Content-Type", "application/octet-stream"),
                    metadata={},
                )
        except Exception:
            return None


class StorageManager:
    """Manages multiple storage backends"""
    
    def __init__(self):
        self._backends: dict[str, StorageBackend] = {}
        self._default_backend: Optional[str] = None
    
    def register_backend(self, name: str, backend: StorageBackend, default: bool = False) -> None:
        self._backends[name] = backend
        if default or self._default_backend is None:
            self._default_backend = name
    
    def get_backend(self, name: Optional[str] = None) -> StorageBackend:
        name = name or self._default_backend
        if name not in self._backends:
            raise ValueError(f"Storage backend not found: {name}")
        return self._backends[name]
    
    def parse_url(self, url: str) -> tuple[str, str]:
        """Parse storage URL to backend and key"""
        parsed = urlparse(url)
        if parsed.scheme in ("s3", "gs", "az", "http", "https"):
            backend_map = {
                "s3": "s3",
                "gs": "gcs",
                "az": "azure",
                "http": "http",
                "https": "http",
            }
            backend = backend_map.get(parsed.scheme, "local")
            key = parsed.path.lstrip("/")
            if parsed.netloc:
                key = f"{parsed.netloc}/{key}"
            return backend, key
        return "local", url
    
    async def upload(self, url: str, file_path: Path, **kwargs) -> StorageObject:
        backend_name, key = self.parse_url(url)
        backend = self.get_backend(backend_name)
        return await backend.upload(key, file_path, **kwargs)
    
    async def download(self, url: str, file_path: Path) -> None:
        backend_name, key = self.parse_url(url)
        backend = self.get_backend(backend_name)
        return await backend.download(key, file_path)
    
    async def get_presigned_url(self, url: str, expires_in: int = 3600) -> str:
        backend_name, key = self.parse_url(url)
        backend = self.get_backend(backend_name)
        return await backend.get_presigned_url(key, expires_in)


def create_storage_manager() -> StorageManager:
    """Create storage manager from settings"""
    manager = StorageManager()
    
    # Local storage (always available)
    manager.register_backend("local", LocalStorage(settings.storage_local_path), default=True)
    
    # S3/MinIO
    if settings.storage_type in ("s3", "minio") and settings.storage_s3_bucket:
        endpoint = settings.storage_minio_endpoint if settings.storage_type == "minio" else None
        manager.register_backend(
            "s3",
            S3Storage(
                bucket=settings.storage_s3_bucket,
                region=settings.storage_s3_region,
                endpoint_url=endpoint,
                access_key=settings.storage_s3_access_key,
                secret_key=settings.storage_s3_secret_key,
            ),
        )
    
    # GCS
    if settings.storage_type == "gcs" and settings.storage_gcs_bucket:
        manager.register_backend(
            "gcs",
            GCSStorage(
                bucket=settings.storage_gcs_bucket,
                credentials_path=str(settings.storage_gcs_credentials_path) if settings.storage_gcs_credentials_path else None,
            ),
        )
    
    # Azure
    if settings.storage_type == "azure" and hasattr(settings, "storage_azure_connection_string"):
        manager.register_backend(
            "azure",
            AzureBlobStorage(
                connection_string=settings.storage_azure_connection_string,
                container=settings.storage_azure_container,
            ),
        )
    
    # HTTP
    manager.register_backend("http", HTTPStorage())
    
    return manager
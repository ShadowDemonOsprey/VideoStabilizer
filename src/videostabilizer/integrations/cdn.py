from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, AsyncIterator
from urllib.parse import urlparse, urlunparse

import aiohttp
import aioboto3

from videostabilizer.config.settings import settings
from videostabilizer.utils.logging import get_logger

logger = get_logger(__name__)


class CDNProvider(str, Enum):
    CLOUDFRONT = "cloudfront"
    CLOUDFLARE = "cloudflare"
    FASTLY = "fastly"
    AZURE_CDN = "azure_cdn"
    GOOGLE_CDN = "google_cdn"
    BUNNY_CDN = "bunny_cdn"
    CUSTOM = "custom"


@dataclass
class CDNConfig:
    provider: CDNProvider
    domain: str  # e.g., cdn.example.com
    origin_domain: str  # e.g., origin.example.com
    
    # Authentication
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    zone_id: Optional[str] = None
    
    # Cache settings
    default_ttl: int = 86400  # 24 hours
    max_ttl: int = 31536000  # 1 year
    stale_while_revalidate: int = 86400
    
    # Purge settings
    purge_all_on_deploy: bool = False
    selective_purge_tags: List[str] = field(default_factory=list)
    
    # Edge functions
    edge_function_enabled: bool = False
    edge_function_script: Optional[str] = None
    
    # Security
    signed_urls_enabled: bool = True
    signed_url_secret: Optional[str] = None
    signed_url_expiry: int = 3600
    
    # Geo
    geo_blocking: List[str] = field(default_factory=list)  # Country codes to block
    geo_allowlist: List[str] = field(default_factory=list)  # Country codes to allow


@dataclass
class CacheRule:
    path_pattern: str
    ttl: int
    cache_key: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)
    bypass_cache: bool = False
    vary_headers: List[str] = field(default_factory=list)


@dataclass
class PurgeRequest:
    urls: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    hostnames: List[str] = field(default_factory=list)
    prefixes: List[str] = field(default_factory=list)
    everything: bool = False


class CDNBackend(ABC):
    """Abstract CDN backend"""
    
    @abstractmethod
    async def purge(self, request: PurgeRequest) -> Dict:
        pass
    
    @abstractmethod
    async def get_cache_status(self, url: str) -> Dict:
        pass
    
    @abstractmethod
    async def create_signed_url(self, url: str, expires_in: int) -> str:
        pass
    
    @abstractmethod
    async def configure_cache_rules(self, rules: List[CacheRule]) -> Dict:
        pass
    
    @abstractmethod
    async def get_analytics(
        self,
        start_time: datetime,
        end_time: datetime,
        metrics: List[str],
        dimensions: List[str],
    ) -> Dict:
        pass
    
    @abstractmethod
    async def setup_edge_function(self, script: str, triggers: List[str]) -> Dict:
        pass


class CloudflareCDN(CDNBackend):
    """Cloudflare CDN integration"""
    
    def __init__(self, config: CDNConfig):
        self.config = config
        self.base_url = "https://api.cloudflare.com/client/v4"
        self._session: Optional[aiohttp.ClientSession] = None
    
    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=aiohttp.ClientTimeout(total=30),
            )
        return self._session
    
    async def _request(self, method: str, path: str, **kwargs) -> Dict:
        url = f"{self.base_url}{path}"
        zone_id = self.config.zone_id
        
        if "{zone_id}" in path:
            path = path.format(zone_id=zone_id)
        
        async with self.session.request(method, url, **kwargs) as resp:
            data = await resp.json()
            if not data.get("success", False):
                raise Exception(f"Cloudflare API error: {data.get('errors', [])}")
            return data.get("result", {})
    
    async def purge(self, request: PurgeRequest) -> Dict:
        payload = {}
        
        if request.everything:
            payload["purge_everything"] = True
        else:
            if request.urls:
                payload["files"] = request.urls
            if request.tags:
                payload["tags"] = request.tags
            if request.hostnames:
                payload["hosts"] = request.hostnames
            if request.prefixes:
                payload["prefixes"] = request.prefixes
        
        return await self._request(
            "POST",
            f"/zones/{{zone_id}}/purge_cache",
            json=payload,
        )
    
    async def get_cache_status(self, url: str) -> Dict:
        # Cloudflare doesn't have direct cache status API
        # Would need to use Logs API or Workers
        return {"url": url, "status": "unknown"}
    
    async def create_signed_url(self, url: str, expires_in: int) -> str:
        if not self.config.signed_url_secret:
            raise ValueError("Signed URL secret not configured")
        
        expires = int(time.time()) + expires_in
        path = urlparse(url).path
        
        # Cloudflare signed URL format
        message = f"{path}:{expires}".encode()
        signature = hmac.new(
            self.config.signed_url_secret.encode(),
            message,
            hashlib.sha256,
        ).hexdigest()
        
        signed_url = f"{url}?expires={expires}&signature={signature}"
        return signed_url
    
    async def configure_cache_rules(self, rules: List[CacheRule]) -> Dict:
        # Create Page Rules or Cache Rules
        results = []
        for rule in rules:
            payload = {
                "targets": [{
                    "target": "url",
                    "constraint": {"operator": "matches", "value": rule.path_pattern},
                }],
                "actions": [
                    {"id": "cache_ttl", "value": rule.ttl},
                ],
            }
            if rule.bypass_cache:
                payload["actions"].append({"id": "bypass_cache", "value": True})
            if rule.vary_headers:
                payload["actions"].append({
                    "id": "vary_header",
                    "value": rule.vary_headers,
                })
            
            result = await self._request(
                "POST",
                f"/zones/{{zone_id}}/rulesets/phases/http_request_cache_settings/entries",
                json=payload,
            )
            results.append(result)
        
        return {"rules_created": len(results)}
    
    async def get_analytics(
        self,
        start_time: datetime,
        end_time: datetime,
        metrics: List[str],
        dimensions: List[str],
    ) -> Dict:
        # Use GraphQL Analytics API
        query = """
        query {
            viewer {
                zones(filter: {zoneTag: $zoneTag}) {
                    httpRequests1dGroups(
                        limit: 1000
                        filter: {
                            date_geq: $startDate
                            date_leq: $endDate
                        }
                    ) {
                        dimensions {
                            date
                            host
                            country
                        }
                        sum {
                            requests
                            bytes
                            cachedBytes
                            threats
                        }
                    }
                }
            }
        }
        """
        
        variables = {
            "zoneTag": self.config.zone_id,
            "startDate": start_time.strftime("%Y-%m-%d"),
            "endDate": end_time.strftime("%Y-%m-%d"),
        }
        
        return await self._request(
            "POST",
            "/graphql",
            json={"query": query, "variables": variables},
        )
    
    async def setup_edge_function(self, script: str, triggers: List[str]) -> Dict:
        # Create Cloudflare Worker
        worker_name = f"videostabilizer-{int(time.time())}"
        
        payload = {
            "name": worker_name,
            "script": script,
            "triggers": [{"type": "http_request"}],
        }
        
        return await self._request(
            "PUT",
            f"/accounts/{{account_id}}/workers/scripts/{worker_name}",
            json=payload,
        )


class CloudFrontCDN(CDNBackend):
    """AWS CloudFront CDN integration"""
    
    def __init__(self, config: CDNConfig):
        self.config = config
        self._cf_client = None
        self._s3_client = None
    
    @property
    def cf_client(self):
        if self._cf_client is None:
            self._cf_client = aioboto3.client(
                "cloudfront",
                aws_access_key_id=self.config.api_key,
                aws_secret_access_key=self.config.api_secret,
            )
        return self._cf_client
    
    async def purge(self, request: PurgeRequest) -> Dict:
        async with self.cf_client as cf:
            if request.everything:
                paths = ["/*"]
            else:
                paths = request.urls or [f"/{p.lstrip('/')}" for p in request.prefixes]
            
            response = await cf.create_invalidation(
                DistributionId=self.config.zone_id,  # Distribution ID
                InvalidationBatch={
                    "Paths": {"Quantity": len(paths), "Items": paths},
                    "CallerReference": f"videostabilizer-{int(time.time())}",
                },
            )
            return {"invalidation_id": response["Invalidation"]["Id"]}
    
    async def get_cache_status(self, url: str) -> Dict:
        # CloudFront doesn't provide per-object cache status
        return {"url": url, "status": "unknown"}
    
    async def create_signed_url(self, url: str, expires_in: int) -> str:
        from botocore.signers import CloudFrontSigner
        import rsa
        
        if not self.config.signed_url_secret:
            raise ValueError("CloudFront private key not configured")
        
        # Load private key
        private_key = rsa.PrivateKey.load_pkcs1(self.config.signed_url_secret.encode())
        
        def rsa_signer(message):
            return rsa.sign(message, private_key, "SHA-1")
        
        signer = CloudFrontSigner(
            self.config.api_key,  # Key pair ID
            rsa_signer,
        )
        
        expires = datetime.utcnow() + timedelta(seconds=expires_in)
        return signer.generate_presigned_url(url, date_less_than=expires)
    
    async def configure_cache_rules(self, rules: List[CacheRule]) -> Dict:
        # CloudFront cache behaviors are configured per distribution
        # This would require updating the distribution config
        return {"message": "Cache behaviors must be configured in distribution settings"}
    
    async def get_analytics(
        self,
        start_time: datetime,
        end_time: datetime,
        metrics: List[str],
        dimensions: List[str],
    ) -> Dict:
        # Use CloudWatch metrics
        async with aioboto3.client("cloudwatch") as cw:
            # Implementation would query CloudWatch
            return {"message": "Use CloudWatch for CloudFront analytics"}
    
    async def setup_edge_function(self, script: str, triggers: List[str]) -> Dict:
        # CloudFront Functions or Lambda@Edge
        return {"message": "Edge functions require Lambda@Edge setup"}


class FastlyCDN(CDNBackend):
    """Fastly CDN integration"""
    
    def __init__(self, config: CDNConfig):
        self.config = config
        self.base_url = "https://api.fastly.com"
        self._session: Optional[aiohttp.ClientSession] = None
    
    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Fastly-Key": self.config.api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=aiohttp.ClientTimeout(total=30),
            )
        return self._session
    
    async def _request(self, method: str, path: str, **kwargs) -> Dict:
        url = f"{self.base_url}{path}"
        async with self.session.request(method, url, **kwargs) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise Exception(f"Fastly API error: {resp.status} - {text}")
            return await resp.json()
    
    async def purge(self, request: PurgeRequest) -> Dict:
        if request.everything:
            return await self._request(
                "POST",
                f"/service/{self.config.zone_id}/purge_all",
            )
        
        results = []
        if request.urls:
            for url in request.urls:
                result = await self._request(
                    "POST",
                    f"/service/{self.config.zone_id}/purge",
                    json={"url": url},
                )
                results.append(result)
        
        if request.tags:
            for tag in request.tags:
                result = await self._request(
                    "POST",
                    f"/service/{self.config.zone_id}/purge/{tag}",
                )
                results.append(result)
        
        return {"purged": len(results)}
    
    async def get_cache_status(self, url: str) -> Dict:
        # Fastly has Debug headers
        return {"url": url, "status": "check Fastly-Debug header"}
    
    async def create_signed_url(self, url: str, expires_in: int) -> str:
        # Fastly uses signed URLs with token authentication
        expires = int(time.time()) + expires_in
        token = hmac.new(
            self.config.signed_url_secret.encode(),
            f"{url}{expires}".encode(),
            hashlib.sha256,
        ).hexdigest()
        
        return f"{url}?token={token}&expires={expires}"
    
    async def configure_cache_rules(self, rules: List[CacheRule]) -> Dict:
        # Fastly uses VCL or Compute@Edge
        return {"message": "Cache rules via VCL snippets or Compute@Edge"}
    
    async def get_analytics(
        self,
        start_time: datetime,
        end_time: datetime,
        metrics: List[str],
        dimensions: List[str],
    ) -> Dict:
        # Fastly Real-time Analytics API
        return {"message": "Use Fastly Analytics API"}
    
    async def setup_edge_function(self, script: str, triggers: List[str]) -> Dict:
        # Fastly Compute@Edge
        return {"message": "Use Fastly Compute@Edge for edge functions"}


class CDNManager:
    """Manages multiple CDN providers"""
    
    def __init__(self):
        self.backends: Dict[CDNProvider, CDNBackend] = {}
        self.primary: Optional[CDNProvider] = None
    
    def register_backend(self, provider: CDNProvider, backend: CDNBackend, primary: bool = False):
        self.backends[provider] = backend
        if primary or self.primary is None:
            self.primary = provider
    
    def get_backend(self, provider: Optional[CDNProvider] = None) -> CDNBackend:
        provider = provider or self.primary
        if not provider:
            raise ValueError("No CDN provider configured")
        if provider not in self.backends:
            raise ValueError(f"CDN provider not registered: {provider}")
        return self.backends[provider]
    
    async def purge_all(self, request: PurgeRequest) -> Dict[str, Dict]:
        """Purge across all registered CDNs"""
        results = {}
        for provider, backend in self.backends.items():
            try:
                results[provider.value] = await backend.purge(request)
            except Exception as e:
                results[provider.value] = {"error": str(e)}
                logger.error(f"Purge failed for {provider.value}", error=str(e))
        return results
    
    async def create_signed_url(
        self,
        url: str,
        expires_in: int = 3600,
        provider: Optional[CDNProvider] = None,
    ) -> str:
        backend = self.get_backend(provider)
        return await backend.create_signed_url(url, expires_in)
    
    def get_cdn_url(self, origin_url: str, provider: Optional[CDNProvider] = None) -> str:
        """Convert origin URL to CDN URL"""
        backend = self.get_backend(provider)
        config = getattr(backend, "config", None)
        if not config:
            return origin_url
        
        parsed = urlparse(origin_url)
        cdn_parsed = parsed._replace(netloc=config.domain)
        return urlunparse(cdn_parsed)
    
    async def warm_cache(self, urls: List[str], provider: Optional[CDNProvider] = None) -> Dict:
        """Pre-warm cache by fetching URLs"""
        backend = self.get_backend(provider)
        results = {"warmed": 0, "failed": 0}
        
        async with aiohttp.ClientSession() as session:
            for url in urls:
                cdn_url = self.get_cdn_url(url, provider)
                try:
                    async with session.head(cdn_url, timeout=10) as resp:
                        if resp.status < 400:
                            results["warmed"] += 1
                        else:
                            results["failed"] += 1
                except Exception:
                    results["failed"] += 1
        
        return results


class EdgeCacheManager:
    """Manages edge caching strategies"""
    
    def __init__(self, cdn_manager: CDNManager):
        self.cdn = cdn_manager
        self.cache_rules: List[CacheRule] = []
        self._setup_default_rules()
    
    def _setup_default_rules(self):
        """Setup default cache rules for video content"""
        self.cache_rules = [
            # Video files - long cache
            CacheRule(
                path_pattern=r".*\.(mp4|mov|webm|mkv|avi)$",
                ttl=31536000,  # 1 year
                cache_key="video",
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            ),
            # Thumbnails/previews - medium cache
            CacheRule(
                path_pattern=r".*/thumbnails/.*\.(jpg|png|webp)$",
                ttl=604800,  # 1 week
                cache_key="thumb",
            ),
            # Manifest/playlist files - short cache
            CacheRule(
                path_pattern=r".*\.(m3u8|mpd)$",
                ttl=300,  # 5 minutes
                cache_key="manifest",
                headers={"Cache-Control": "public, max-age=300, must-revalidate"},
            ),
            # API responses - no cache
            CacheRule(
                path_pattern=r".*/api/.*",
                ttl=0,
                bypass_cache=True,
            ),
            # Job status - very short cache
            CacheRule(
                path_pattern=r".*/jobs/.*/progress",
                ttl=5,
                cache_key="progress",
            ),
        ]
    
    def add_rule(self, rule: CacheRule):
        self.cache_rules.append(rule)
    
    async def apply_rules(self, provider: Optional[CDNProvider] = None) -> Dict:
        backend = self.cdn.get_backend(provider)
        return await backend.configure_cache_rules(self.cache_rules)
    
    def get_cache_key(self, request_path: str, query_params: Dict) -> str:
        """Generate cache key for request"""
        # Match against rules
        for rule in self.cache_rules:
            if self._match_pattern(request_path, rule.path_pattern):
                if rule.cache_key:
                    # Include relevant query params in key
                    relevant_params = {
                        k: v for k, v in query_params.items()
                        if k in ["quality", "format", "codec"]
                    }
                    param_str = "&".join(f"{k}={v}" for k, v in sorted(relevant_params.items()))
                    return f"{rule.cache_key}:{request_path}:{param_str}"
                return f"default:{request_path}"
        return f"default:{request_path}"
    
    def _match_pattern(self, path: str, pattern: str) -> bool:
        import re
        return bool(re.match(pattern, path))


def create_cdn_manager() -> CDNManager:
    """Create CDN manager from settings"""
    manager = CDNManager()
    
    # Cloudflare
    if hasattr(settings, "cloudflare_api_key") and settings.cloudflare_api_key:
        config = CDNConfig(
            provider=CDNProvider.CLOUDFLARE,
            domain=settings.cloudflare_domain,
            origin_domain=settings.cloudflare_origin_domain,
            api_key=settings.cloudflare_api_key,
            zone_id=settings.cloudflare_zone_id,
            signed_url_secret=settings.cloudflare_signed_url_secret,
        )
        manager.register_backend(CDNProvider.CLOUDFLARE, CloudflareCDN(config), primary=True)
    
    # CloudFront
    if hasattr(settings, "cloudfront_distribution_id") and settings.cloudfront_distribution_id:
        config = CDNConfig(
            provider=CDNProvider.CLOUDFRONT,
            domain=settings.cloudfront_domain,
            origin_domain=settings.cloudfront_origin_domain,
            api_key=settings.cloudfront_key_pair_id,
            api_secret=settings.cloudfront_private_key,
            zone_id=settings.cloudfront_distribution_id,
        )
        manager.register_backend(CDNProvider.CLOUDFRONT, CloudFrontCDN(config))
    
    # Fastly
    if hasattr(settings, "fastly_service_id") and settings.fastly_service_id:
        config = CDNConfig(
            provider=CDNProvider.FASTLY,
            domain=settings.fastly_domain,
            origin_domain=settings.fastly_origin_domain,
            api_key=settings.fastly_api_key,
            zone_id=settings.fastly_service_id,
        )
        manager.register_backend(CDNProvider.FASTLY, FastlyCDN(config))
    
    return manager
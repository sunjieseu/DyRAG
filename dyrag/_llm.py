import json
import numpy as np
from typing import Optional, List, Any, Callable

try:
    import aioboto3
    _BOTO3_AVAILABLE = True
except ImportError:
    _BOTO3_AVAILABLE = False

from openai import AsyncOpenAI, AsyncAzureOpenAI, APIConnectionError, RateLimitError, InternalServerError
from openai import APIStatusError

# Handle compatibility with different openai versions
try:
    from openai import HTTPStatusError
except ImportError:
    # HTTPStatusError might not exist in older versions
    HTTPStatusError = Exception

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
import os

from ._utils import compute_args_hash, wrap_embedding_func_with_attrs
from .base import BaseKVStorage

global_openai_async_client = None
global_azure_openai_async_client = None
global_amazon_bedrock_async_client = None
global_nvidia_async_client = None


def get_openai_async_client_instance():
    global global_openai_async_client
    if global_openai_async_client is None:
        global_openai_async_client = AsyncOpenAI()
    return global_openai_async_client


def get_azure_openai_async_client_instance():
    global global_azure_openai_async_client
    if global_azure_openai_async_client is None:
        global_azure_openai_async_client = AsyncAzureOpenAI()
    return global_azure_openai_async_client


def get_amazon_bedrock_async_client_instance():
    if not _BOTO3_AVAILABLE:
        raise ImportError("aioboto3 is not installed; Amazon Bedrock support unavailable")
    global global_amazon_bedrock_async_client
    if global_amazon_bedrock_async_client is None:
        global_amazon_bedrock_async_client = aioboto3.Session()
    return global_amazon_bedrock_async_client


def get_nvidia_async_client_instance():
    global global_nvidia_async_client
    if global_nvidia_async_client is None:
        nvidia_api_key = os.getenv("NVIDIA_API_KEY")
        if not nvidia_api_key:
            raise ValueError("NVIDIA_API_KEY environment variable is not set")
        global_nvidia_async_client = AsyncOpenAI(
            api_key=nvidia_api_key,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=300.0  # 300 seconds timeout for NVIDIA API requests
        )
    return global_nvidia_async_client


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def openai_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    openai_async_client = get_openai_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    response = await openai_async_client.chat.completions.create(
        model=model, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response.choices[0].message.content, "model": model}}
        )
        await hashing_kv.index_done_callback()
    return response.choices[0].message.content


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def amazon_bedrock_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    amazon_bedrock_async_client = get_amazon_bedrock_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    messages.extend(history_messages)
    messages.append({"role": "user", "content": [{"text": prompt}]})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    inference_config = {
        "temperature": 0,
        "maxTokens": 4096 if "max_tokens" not in kwargs else kwargs["max_tokens"],
    }

    async with amazon_bedrock_async_client.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1")
    ) as bedrock_runtime:
        if system_prompt:
            response = await bedrock_runtime.converse(
                modelId=model, messages=messages, inferenceConfig=inference_config,
                system=[{"text": system_prompt}]
            )
        else:
            response = await bedrock_runtime.converse(
                modelId=model, messages=messages, inferenceConfig=inference_config,
            )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response["output"]["message"]["content"][0]["text"], "model": model}}
        )
        await hashing_kv.index_done_callback()
    return response["output"]["message"]["content"][0]["text"]


def create_amazon_bedrock_complete_function(model_id: str) -> Callable:
    """
    Factory function to dynamically create completion functions for Amazon Bedrock

    Args:
        model_id (str): Amazon Bedrock model identifier (e.g., "us.anthropic.claude-3-sonnet-20240229-v1:0")

    Returns:
        Callable: Generated completion function
    """
    async def bedrock_complete(
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: List[Any] = [],
        **kwargs
    ) -> str:
        return await amazon_bedrock_complete_if_cache(
            model_id,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            **kwargs
        )
    
    # Set function name for easier debugging
    bedrock_complete.__name__ = f"{model_id}_complete"
    
    return bedrock_complete


async def gpt_4o_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        "gpt-3.5-turbo",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def gpt_4o_mini_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(embedding_dim=1024, max_token_size=8192)
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def amazon_bedrock_embedding(texts: list[str], input_type: str = "passage") -> np.ndarray:
    amazon_bedrock_async_client = get_amazon_bedrock_async_client_instance()

    async with amazon_bedrock_async_client.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1")
    ) as bedrock_runtime:
        embeddings = []
        for text in texts:
            body = json.dumps(
                {
                    "inputText": text,
                    "dimensions": 1024,
                }
            )
            response = await bedrock_runtime.invoke_model(
                modelId="amazon.titan-embed-text-v2:0", body=body,
            )
            response_body = await response.get("body").read()
            embeddings.append(json.loads(response_body))
    return np.array([dp["embedding"] for dp in embeddings])


@wrap_embedding_func_with_attrs(embedding_dim=1536, max_token_size=8192)
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def openai_embedding(texts: list[str], input_type: str = "passage") -> np.ndarray:
    openai_async_client = get_openai_async_client_instance()
    response = await openai_async_client.embeddings.create(
        model="text-embedding-3-small", input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def azure_openai_complete_if_cache(
    deployment_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    azure_openai_client = get_azure_openai_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(deployment_name, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    response = await azure_openai_client.chat.completions.create(
        model=deployment_name, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {
                args_hash: {
                    "return": response.choices[0].message.content,
                    "model": deployment_name,
                }
            }
        )
        await hashing_kv.index_done_callback()
    return response.choices[0].message.content


async def azure_gpt_4o_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await azure_openai_complete_if_cache(
        "gpt-4o",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def azure_gpt_4o_mini_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await azure_openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(embedding_dim=1536, max_token_size=8192)
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def azure_openai_embedding(texts: list[str], input_type: str = "passage") -> np.ndarray:
    azure_openai_client = get_azure_openai_async_client_instance()
    response = await azure_openai_client.embeddings.create(
        model="text-embedding-3-small", input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])


def is_retryable_nvidia_error(exception):
    """Check if an exception is retryable for NVIDIA API calls."""
    # Rate limiting errors (429)
    if isinstance(exception, RateLimitError):
        return True
    
    # Connection errors
    if isinstance(exception, APIConnectionError):
        return True
    
    # Internal server errors (5xx)
    if isinstance(exception, InternalServerError):
        return True
    
    # HTTP status errors - check for specific status codes
    if isinstance(exception, (APIStatusError, HTTPStatusError)):
        status_code = exception.status_code if hasattr(exception, 'status_code') else None
        if status_code in {429, 500, 502, 503, 504}:
            logger.warning(f"Retryable NVIDIA API error: {status_code} - {exception}")
            return True
    
    # Check for specific error messages indicating retryable issues
    error_message = str(exception).lower()
    retryable_phrases = [
        "gateway timeout",
        "too many requests",
        "service unavailable",
        "internal server error",
        "connection reset",
        "connection aborted",
        "timed out",
        "unavailable",
        "retry",
    ]
    
    for phrase in retryable_phrases:
        if phrase in error_message:
            logger.warning(f"Retryable NVIDIA error detected: {exception}")
            return True
    
    return False


def get_nvidia_retry_wait(exc):
    """Custom wait function for NVIDIA API retries with longer waits for rate limiting."""
    # Extract wait time from Retry-After header if present (for 429 errors)
    retry_after = None
    
    if hasattr(exc, 'response') and exc.response is not None:
        retry_after = exc.response.headers.get('Retry-After')
    
    if retry_after:
        try:
            wait_seconds = float(retry_after)
            logger.info(f"Rate limit response suggests waiting {wait_seconds} seconds")
            return wait_seconds
        except (ValueError, TypeError):
            pass
    
    # For rate limit errors, use much longer wait times
    if isinstance(exc, (RateLimitError, HTTPStatusError)):
        status_code = getattr(exc, 'status_code', None)
        if status_code == 429:
            # NVIDIA rate limit - use very long exponential backoff
            return wait_exponential(multiplier=2, min=30, max=180)(exc)
    
    # For other errors, use standard exponential backoff
    return wait_exponential(multiplier=1, min=10, max=60)(exc)


@retry(
    stop=stop_after_attempt(15),
    wait=get_nvidia_retry_wait,
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, InternalServerError, APIStatusError, HTTPStatusError)),
)
async def nvidia_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    nvidia_client = get_nvidia_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    try:
        response = await nvidia_client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )
    except Exception as e:
        # Additional check for retryable errors that might not be caught by tenacity
        if is_retryable_nvidia_error(e):
            logger.warning(f"NVIDIA API call failed with retryable error: {e}")
            raise  # Re-raise to trigger retry
        raise  # Non-retryable error, propagate it

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response.choices[0].message.content, "model": model}}
        )
        await hashing_kv.index_done_callback()
    return response.choices[0].message.content


async def nvidia_llama_3_1_8b_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await nvidia_complete_if_cache(
        "meta/llama-3.1-8b-instruct",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def nvidia_llama_3_1_70b_complete(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await nvidia_complete_if_cache(
        "meta/llama-3.1-70b-instruct",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(embedding_dim=1024, max_token_size=8191)
@retry(
    stop=stop_after_attempt(15),
    wait=get_nvidia_retry_wait,
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, InternalServerError, APIStatusError, HTTPStatusError)),
)
async def nvidia_embedding(texts: list[str], input_type: str = "passage") -> np.ndarray:
    nvidia_client = get_nvidia_async_client_instance()
    try:
        response = await nvidia_client.embeddings.create(
            model="nvidia/nv-embedqa-e5-v5", input=texts, encoding_format="float",
            extra_body={"input_type": input_type}
        )
    except Exception as e:
        # Additional check for retryable errors
        if is_retryable_nvidia_error(e):
            logger.warning(f"NVIDIA embedding API call failed with retryable error: {e}")
            raise  # Re-raise to trigger retry
        raise  # Non-retryable error, propagate it
    
    return np.array([dp.embedding for dp in response.data])

"""PydanticAI agent factory for type-safe LLM interactions."""

import logging
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from video_generator.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

T = TypeVar("T", bound=BaseModel)


def create_agent(
    result_type: type[T],
    system_prompt: str,
    model: str | None = None,
    retries: int = 2,
) -> Agent[None, T]:
    """Create a PydanticAI agent with structured output.

    Args:
        result_type: Pydantic model for structured output
        system_prompt: System prompt for the agent
        model: LLM model to use (defaults to settings)
        retries: Number of retries on failure

    Returns:
        Configured PydanticAI Agent

    Example:
        >>> class ShotPlan(BaseModel):
        ...     shots: list[str]
        ...
        >>> agent = create_agent(ShotPlan, "You are a video planner...")
        >>> result = await agent.run("Plan a demo video for...")
        >>> print(result.output.shots)
    """
    model_name = model or settings.default_llm_model

    # Create OpenAI model with provider
    provider = OpenAIProvider(api_key=settings.openai_api_key)
    llm = OpenAIChatModel(model_name, provider=provider)

    # Create agent with structured output
    agent = Agent(
        model=llm,
        output_type=result_type,
        system_prompt=system_prompt,
        retries=retries,
    )

    logger.debug(f"Created agent with model: {model_name}, result_type: {result_type.__name__}")

    return agent


def create_text_agent(
    system_prompt: str,
    model: str | None = None,
    retries: int = 2,
) -> Agent[None, str]:
    """Create a PydanticAI agent that returns plain text.

    Args:
        system_prompt: System prompt for the agent
        model: LLM model to use
        retries: Number of retries

    Returns:
        Agent that returns string output
    """
    model_name = model or settings.default_llm_model

    # Create OpenAI model with provider
    provider = OpenAIProvider(api_key=settings.openai_api_key)
    llm = OpenAIChatModel(model_name, provider=provider)

    agent = Agent(
        model=llm,
        output_type=str,
        system_prompt=system_prompt,
        retries=retries,
    )

    return agent


async def run_with_retry(
    agent: Agent,
    prompt: str,
    max_retries: int = 3,
) -> Any:
    """Run agent with retry logic.

    Args:
        agent: PydanticAI agent
        prompt: User prompt
        max_retries: Maximum retry attempts

    Returns:
        Agent result data

    Raises:
        Exception: If all retries fail
    """
    last_error = None

    logger.info(f"🚀 Starting agent run (max_retries={max_retries})")
    logger.info(f"📝 Prompt length: {len(prompt)} chars")
    logger.debug(f"📝 Prompt preview: {prompt[:500]}...")

    for attempt in range(max_retries):
        try:
            logger.info(f"🔄 Attempt {attempt + 1}/{max_retries} - Calling agent.run()...")
            result = await agent.run(prompt)

            logger.info(f"✅ Agent returned successfully!")
            logger.info(f"📦 Result type: {type(result)}")
            logger.info(f"📦 Result attributes: {dir(result)}")
            logger.info(f"📦 Output type: {type(result.output)}")
            logger.info(f"📦 Output value: {result.output}")

            return result.output
        except Exception as e:
            last_error = e
            logger.error(f"❌ Agent attempt {attempt + 1} failed: {type(e).__name__}: {e}")
            import traceback
            logger.error(f"📋 Traceback:\n{traceback.format_exc()}")
            if attempt < max_retries - 1:
                import asyncio
                wait_time = 1 * (attempt + 1)
                logger.info(f"⏳ Waiting {wait_time}s before retry...")
                await asyncio.sleep(wait_time)

    logger.error(f"💀 All {max_retries} attempts failed. Last error: {last_error}")
    raise last_error

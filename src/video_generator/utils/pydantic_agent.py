"""PydanticAI agent factory for type-safe LLM interactions."""

import logging
import os
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from video_generator.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

T = TypeVar("T", bound=BaseModel)


def create_agent(
    result_type: type[T],
    system_prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
    verbosity: str | None = None,
    retries: int = 2,
) -> Agent[None, T]:
    """Create a PydanticAI agent with structured output.

    Supports GPT-5 (Responses API with reasoning) and GPT-4 (Chat Completions).

    Args:
        result_type: Pydantic model for structured output
        system_prompt: System prompt for the agent
        model: LLM model to use (defaults to settings.default_llm_model)
        reasoning_effort: GPT-5 reasoning effort (minimal, low, medium, high)
        verbosity: GPT-5 text verbosity (low, medium, high)
        retries: Number of retries on failure

    Returns:
        Configured PydanticAI Agent

    Example:
        >>> class ShotPlan(BaseModel):
        ...     shots: list[str]
        ...
        >>> agent = create_agent(
        ...     ShotPlan,
        ...     "You are a video planner...",
        ...     reasoning_effort="medium"  # For complex planning
        ... )
        >>> result = await agent.run("Plan a demo video for...")
        >>> print(result.output.shots)
    """
    model_name = model or settings.default_llm_model

    # Ensure OPENAI_API_KEY is set in environment
    if settings.openai_api_key:
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key

    # Create model settings
    model_settings = {}

    # GPT-5 uses Responses API with reasoning settings
    if model_name.startswith("gpt-5"):
        # Reasoning effort (minimal=fastest, low, medium, high=thorough)
        if reasoning_effort:
            model_settings["openai_reasoning_effort"] = reasoning_effort
        else:
            model_settings["openai_reasoning_effort"] = settings.gpt5_reasoning_effort

        # Text verbosity (low=concise, medium, high=detailed)
        if verbosity:
            model_settings["openai_text_verbosity"] = verbosity
        else:
            model_settings["openai_text_verbosity"] = settings.gpt5_text_verbosity

        # Disable reasoning IDs to prevent model confusion
        model_settings["openai_send_reasoning_ids"] = False

        # Reasoning summary (if enabled)
        if settings.gpt5_reasoning_summary != "none":
            model_settings["openai_reasoning_summary"] = settings.gpt5_reasoning_summary

        # Max tokens for GPT-5
        if settings.gpt5_max_completion_tokens:
            model_settings["max_tokens"] = settings.gpt5_max_completion_tokens

        # Create Responses API model
        llm = OpenAIResponsesModel(model_name)

        logger.info(
            f"Creating GPT-5 agent: model={model_name}, "
            f"effort={model_settings.get('openai_reasoning_effort')}, "
            f"verbosity={model_settings.get('openai_text_verbosity')}"
        )
    else:
        # GPT-4 and other models use Chat Completions API
        if settings.max_tokens:
            model_settings["max_tokens"] = settings.max_tokens

        llm = OpenAIChatModel(model_name)

        logger.info(f"Creating agent: model={model_name}")

    # Create agent with structured output
    agent = Agent(
        model=llm,
        output_type=result_type,
        system_prompt=system_prompt,
        model_settings=model_settings if model_settings else None,
        retries=retries,
    )

    logger.debug(f"Agent created: model={model_name}, result_type={result_type.__name__}")

    return agent


def create_text_agent(
    system_prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
    retries: int = 2,
) -> Agent[None, str]:
    """Create a PydanticAI agent that returns plain text.

    Args:
        system_prompt: System prompt for the agent
        model: LLM model to use
        reasoning_effort: GPT-5 reasoning effort
        retries: Number of retries

    Returns:
        Agent that returns string output
    """
    model_name = model or settings.default_llm_model

    # Ensure OPENAI_API_KEY is set
    if settings.openai_api_key:
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key

    model_settings = {}

    if model_name.startswith("gpt-5"):
        model_settings["openai_reasoning_effort"] = reasoning_effort or settings.gpt5_reasoning_effort
        model_settings["openai_text_verbosity"] = settings.gpt5_text_verbosity
        model_settings["openai_send_reasoning_ids"] = False
        if settings.gpt5_max_completion_tokens:
            model_settings["max_tokens"] = settings.gpt5_max_completion_tokens
        llm = OpenAIResponsesModel(model_name)
    else:
        if settings.max_tokens:
            model_settings["max_tokens"] = settings.max_tokens
        llm = OpenAIChatModel(model_name)

    agent = Agent(
        model=llm,
        output_type=str,
        system_prompt=system_prompt,
        model_settings=model_settings if model_settings else None,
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
    logger.debug(f"📝 Prompt length: {len(prompt)} chars")

    for attempt in range(max_retries):
        try:
            logger.info(f"🔄 Attempt {attempt + 1}/{max_retries}")
            result = await agent.run(prompt)

            logger.info(f"✅ Agent completed successfully")
            logger.debug(f"📦 Output type: {type(result.output)}")

            return result.output
        except Exception as e:
            last_error = e
            logger.warning(f"❌ Attempt {attempt + 1} failed: {type(e).__name__}: {e}")
            if attempt < max_retries - 1:
                import asyncio
                wait_time = 1 * (attempt + 1)
                logger.info(f"⏳ Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)

    logger.error(f"💀 All {max_retries} attempts failed")
    raise last_error

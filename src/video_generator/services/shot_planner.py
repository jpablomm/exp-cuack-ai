"""Shot Planner - Element-based shot planning.

This planner uses the SiteModel to plan shots with direct element references,
eliminating the need for action parsing. The LLM plans using element IDs,
and execution looks up the locator from the registry.

Architecture:
- LLM outputs element_id="btn_create_project" → Direct registry lookup
- No parsing needed - reduces LLM calls from 40+ to just 1-2
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from video_generator.config import get_settings
from video_generator.models.site_model import (
    ActionType,
    PlannedAction,
    PlannedShot,
    ShotPlan,
    SiteModel,
)
from video_generator.utils.pydantic_agent import create_agent, run_with_retry

logger = logging.getLogger(__name__)
settings = get_settings()


# =============================================================================
# Agent Output Models
# =============================================================================


class PlannedActionOutput(BaseModel):
    """LLM output for a single action."""

    type: str = Field(description="Action type: click, type, scroll, hover, wait, navigate")
    element_id: str | None = Field(
        default=None,
        description="Element ID from the site model (e.g., 'btn_create_project')",
    )
    value: str | None = Field(
        default=None,
        description="Value for type/scroll actions",
    )
    duration_ms: int = Field(
        default=500,
        description="Action duration in milliseconds",
    )


class PlannedShotOutput(BaseModel):
    """LLM output for a single shot."""

    sequence: int = Field(description="Shot number (1-indexed)")
    page_url: str | None = Field(
        default=None,
        description="URL if navigating to a different page",
    )
    description: str = Field(description="Human description for narration")
    actions: list[PlannedActionOutput] = Field(
        description="Actions using element IDs from the site model"
    )
    duration_ms: int = Field(
        default=3000,
        description="Total shot duration",
    )
    focus_element_id: str | None = Field(
        default=None,
        description="Element to zoom into",
    )
    highlight_element_ids: list[str] = Field(
        default_factory=list,
        description="Elements to highlight",
    )


class ShotPlanOutput(BaseModel):
    """LLM output for the complete shot plan."""

    shots: list[PlannedShotOutput] = Field(description="Planned shots")
    summary: str = Field(description="Brief summary of the video")


# =============================================================================
# System Prompt
# =============================================================================


SHOT_PLANNER_V2_PROMPT = """You are a professional video producer creating engaging product demo videos.

## Your Task
Create a shot-by-shot plan for a demo video using the provided site model.

## Critical Rules

1. **Use Element IDs**: Every action MUST reference an element by its exact ID from the site model.
   - CORRECT: element_id="btn_create_project"
   - WRONG: element_id="Create Project button" (this is a name, not an ID)

2. **Interactive Shots**: Every shot needs at least 1 action. Static shots are boring.
   - Good: scroll, hover, click, type
   - Avoid: shots with no actions

3. **Show Results**: After clicking, include a wait action to show the result.

4. **Use Available Elements**: Only reference elements that exist in the site model.
   - If an element doesn't exist, don't invent it.

## Action Types

- **click**: Click an element (requires element_id)
- **type**: Type text into an input (requires element_id + value)
- **hover**: Hover over an element (requires element_id)
- **scroll**: Scroll the page (value: pixel amount like "300" or "down")
- **wait**: Pause for effect (duration_ms determines length)
- **navigate**: Go to a URL (value: the URL)

## Shot Flow

1. **Intro**: Overview the page (scroll to show content)
2. **Demo**: Perform the main action the user wants to see
3. **Result**: Show what happens after the action
4. **Outro**: Final state or summary

## Example Plan

For goal "Show how to create a project":

```json
{
  "shots": [
    {
      "sequence": 1,
      "description": "Overview the dashboard",
      "actions": [
        {"type": "scroll", "value": "300", "duration_ms": 1000},
        {"type": "scroll", "value": "-300", "duration_ms": 1000}
      ],
      "duration_ms": 3000
    },
    {
      "sequence": 2,
      "description": "Click the Create Project button",
      "actions": [
        {"type": "hover", "element_id": "btn_create_project_a1b2", "duration_ms": 500},
        {"type": "click", "element_id": "btn_create_project_a1b2", "duration_ms": 500}
      ],
      "duration_ms": 2000,
      "focus_element_id": "btn_create_project_a1b2"
    },
    {
      "sequence": 3,
      "description": "Fill in the project name",
      "actions": [
        {"type": "click", "element_id": "input_project_name_c3d4", "duration_ms": 300},
        {"type": "type", "element_id": "input_project_name_c3d4", "value": "My New Project", "duration_ms": 1500}
      ],
      "duration_ms": 3000
    },
    {
      "sequence": 4,
      "description": "Submit the form",
      "actions": [
        {"type": "click", "element_id": "btn_submit_e5f6", "duration_ms": 500},
        {"type": "wait", "duration_ms": 1500}
      ],
      "duration_ms": 3000,
      "focus_element_id": "btn_submit_e5f6"
    }
  ],
  "summary": "A demo showing how to create a new project in 4 steps"
}
```

Remember: Use EXACT element IDs from the site model, not element names!
"""


# =============================================================================
# Shot Planner
# =============================================================================


class ShotPlanner:
    """Plans video shots using element IDs from SiteModel.

    This planner eliminates action parsing by having the LLM
    directly reference elements by their unique IDs.
    """

    def __init__(
        self,
        reasoning_effort: str = "medium",
    ):
        """Initialize the planner.

        Args:
            reasoning_effort: GPT-5 reasoning effort level
        """
        self.reasoning_effort = reasoning_effort

    async def plan(
        self,
        site_model: SiteModel,
        goal: str,
        max_shots: int = 10,
    ) -> ShotPlan:
        """Plan video shots using the site model.

        Args:
            site_model: Complete site model with element registry
            goal: User's goal for the video
            max_shots: Maximum number of shots

        Returns:
            ShotPlan with element-based actions
        """
        logger.info(f"Planning shots for goal: {goal}")

        # Get compact site context for LLM
        site_context = site_model.to_planner_context()

        # Build the prompt
        prompt = f"""Plan a demo video for the following:

**Goal:** {goal}
**Max Shots:** {max_shots}

**Available Site Elements:**
{site_context}

Create a shot plan using the element IDs listed above.
Remember: Use EXACT element IDs (like "btn_create_project_a1b2"), NOT element names!
"""

        # Create planning agent
        agent = create_agent(
            result_type=ShotPlanOutput,
            system_prompt=SHOT_PLANNER_V2_PROMPT,
            reasoning_effort=self.reasoning_effort,
        )

        # Run the agent (single LLM call!)
        result = await run_with_retry(agent, prompt)

        # Convert to ShotPlan
        shot_plan = self._convert_to_shot_plan(result, site_model)

        logger.info(f"Planned {len(shot_plan.shots)} shots with {self._count_actions(shot_plan)} actions")

        return shot_plan

    def _convert_to_shot_plan(
        self,
        output: ShotPlanOutput,
        site_model: SiteModel,
    ) -> ShotPlan:
        """Convert LLM output to validated ShotPlan.

        Validates that all element IDs exist in the site model.
        """
        shots = []

        for shot_output in output.shots:
            # Convert actions
            actions = []
            for action_output in shot_output.actions:
                action = self._convert_action(action_output, site_model)
                if action:
                    actions.append(action)

            # Validate element IDs
            focus_element_id = shot_output.focus_element_id
            if focus_element_id and not site_model.get_element(focus_element_id):
                logger.warning(f"Focus element not found: {focus_element_id}")
                focus_element_id = None

            highlight_ids = [
                eid for eid in shot_output.highlight_element_ids
                if site_model.get_element(eid)
            ]

            # Determine the correct page URL:
            # 1. If AI specified a page_url, use it
            # 2. Otherwise, infer from the first action's element (look up which page it's on)
            # 3. Fall back to base_url if no elements
            page_url = shot_output.page_url
            if not page_url:
                # Find the first element with a valid ID and use its page_url
                for action in actions:
                    if action.element_id:
                        element = site_model.get_element(action.element_id)
                        if element:
                            page_url = element.page_url
                            logger.debug(f"Shot {shot_output.sequence}: Inferred page_url from element {action.element_id}: {page_url}")
                            break

            if not page_url:
                page_url = site_model.base_url

            shot = PlannedShot(
                sequence=shot_output.sequence,
                page_url=page_url,
                description=shot_output.description,
                actions=actions,
                duration_ms=shot_output.duration_ms,
                focus_element_id=focus_element_id,
                highlight_element_ids=highlight_ids,
            )
            shots.append(shot)

        shot_plan = ShotPlan(
            shots=shots,
            summary=output.summary,
        )
        shot_plan.calculate_duration()

        return shot_plan

    def _convert_action(
        self,
        output: PlannedActionOutput,
        site_model: SiteModel,
    ) -> PlannedAction | None:
        """Convert and validate a single action.

        Returns None if the element doesn't exist.
        """
        # Map action type
        action_type_map = {
            "click": ActionType.CLICK,
            "type": ActionType.TYPE,
            "scroll": ActionType.SCROLL,
            "hover": ActionType.HOVER,
            "wait": ActionType.WAIT,
            "navigate": ActionType.NAVIGATE,
            "select": ActionType.SELECT,
            "check": ActionType.CHECK,
            "uncheck": ActionType.UNCHECK,
        }

        action_type = action_type_map.get(output.type.lower())
        if not action_type:
            logger.warning(f"Unknown action type: {output.type}")
            return None

        # Validate element ID exists
        element_id = output.element_id
        if element_id:
            element = site_model.get_element(element_id)
            if not element:
                # Try to find by partial match
                element_id = self._find_similar_element(element_id, site_model)
                if not element_id:
                    logger.warning(f"Element not found: {output.element_id}")
                    return None

        return PlannedAction(
            type=action_type,
            element_id=element_id,
            value=output.value,
            duration_ms=output.duration_ms,
        )

    def _find_similar_element(
        self,
        element_id: str,
        site_model: SiteModel,
    ) -> str | None:
        """Try to find a similar element ID.

        Handles cases where LLM outputs a slightly wrong ID.
        """
        element_id_lower = element_id.lower()

        for registered_id in site_model.element_registry.keys():
            # Check if the base name matches
            if element_id_lower in registered_id.lower():
                logger.debug(f"Found similar element: {element_id} -> {registered_id}")
                return registered_id

        return None

    def _count_actions(self, shot_plan: ShotPlan) -> int:
        """Count total actions across all shots."""
        return sum(len(shot.actions) for shot in shot_plan.shots)


# =============================================================================
# Factory Function
# =============================================================================


async def plan_shots(
    site_model: SiteModel,
    goal: str,
    max_shots: int = 10,
    reasoning_effort: str = "medium",
) -> ShotPlan:
    """Plan video shots using a site model.

    Convenience function for shot planning.

    Args:
        site_model: Complete site model
        goal: User's goal
        max_shots: Maximum shots
        reasoning_effort: GPT-5 reasoning level

    Returns:
        ShotPlan with element-based actions
    """
    planner = ShotPlanner(reasoning_effort=reasoning_effort)
    return await planner.plan(site_model, goal, max_shots)

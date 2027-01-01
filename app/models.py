from django.db import models
from django.conf import settings
import os, asyncio, dotenv
from typing import Any
from github import Github, Auth
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent, AgentOutput, ToolCall, ToolCallResult, AgentWorkflow
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.workflow import Context


class Recipe(models.Model):
    title = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    time_minutes = models.IntegerField()
    price = models.DecimalField(max_digits=5, decimal_places=2)

    def __str__(self):
        return self.title


class RecipeRating(models.Model):
    recipe = models.ForeignKey(
        Recipe, on_delete=models.CASCADE, related_name="ratings"
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE
    )
    stars = models.PositiveSmallIntegerField(
        choices=[(i, f"{i} star{'s' if i>1 else ''}") for i in range(1, 6)]
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("recipe", "user")
        ordering = ["-created_at"]
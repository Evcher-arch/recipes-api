repo_url = "https://github.com/Evcher-arch/recipes-api.git"

import os, asyncio, dotenv
from typing import Any
from github import Github, Auth
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent, AgentOutput, ToolCall, ToolCallResult, AgentWorkflow
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.workflow import Context


dotenv.load_dotenv()

llm = OpenAI(
    model=os.getenv("OPENAI_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)
token = os.getenv('GITHUB_TOKEN')
git = Github(auth=Auth.Token(token)) if token else None

github_client = Github(os.getenv("GITHUB_TOKEN")) if os.getenv("GITHUB_TOKEN") else Github()
full_repo_name = os.getenv("REPOSITORY")
pr_number = os.getenv("PR_NUMBER")

if git is not None:
    repo = git.get_repo(full_repo_name)
    print(repo.full_name)

def get_pr_details(pr_number: int) -> dict[str, Any]:
    """Return GitHub pull request metadata and commit SHAs for a PR number."""
    pr = repo.get_pull(pr_number)

    # Для первой проверки достаточно двух полей.
    return {
        "user": pr.user.login,
        "title": pr.title,
        "body": pr.body,
        "diff_url": pr.diff_url,
        "state": pr.state,
        "head_sha": pr.head.sha,
        "commit_shas": [e.sha for e in pr.get_commits()],
    }

def get_commit_details(commit_sha: str) -> list[dict[str, Any]]:
    """Return changed files, line counts and patches for one commit SHA."""
    commit = repo.get_commit(commit_sha)
    changed_files = []
    for changed_file in commit.files:
        changed_files.append({
            "filename": changed_file.filename,
            "status": changed_file.status,
            "additions": changed_file.additions,
            "deletions": changed_file.deletions,
            "changes": changed_file.changes,
            "patch": changed_file.patch,
        })
    return changed_files

def get_file_contents(path: str, ref: str | None = None) -> str:
    """Read a repository file. If ref is omitted, use the default branch."""
    if ref is None:
        content = repo.get_contents(path)
    else:
        content = repo.get_contents(path, ref=ref)
    if isinstance(content, list):
        raise IsADirectoryError(path)
    return content.decoded_content.decode("utf-8")

async def add_context_to_state(ctx: Context, summary: str) -> str:
    """Save the gathered PR context for the commentor agent."""
    async with ctx.store.edit_state() as workflow_state:
        workflow_state["state"]["gathered_contexts"] = summary
    return "Context saved."

async def add_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Save the draft PR review comment."""
    async with ctx.store.edit_state() as workflow_state:
        workflow_state["state"]["draft_comment"] = draft_comment
    return "Draft comment saved."

async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Save the checked Markdown review before posting it to GitHub."""
    async with ctx.store.edit_state() as workflow_state:
        workflow_state["state"]["final_review"] = final_review
    return "Final review saved."

def post_review_to_github(pr_number: int, comment: str) -> str:
    """Submit the final Markdown review to the specified GitHub pull request."""
    pr = repo.get_pull(pr_number)
    review = pr.create_review(body=comment, event="COMMENT")
    return f"Final review sent to GitHub: {review.html_url}"

post_review_tool = FunctionTool.from_defaults(fn=post_review_to_github)

context_agent = FunctionAgent(
    name="ContextAgent",
    description="Gathers all the needed context for pull review",
    llm=llm,
    tools=[
        FunctionTool.from_defaults(fn=get_pr_details),
        FunctionTool.from_defaults(fn=get_commit_details),
        FunctionTool.from_defaults(fn=get_file_contents),
        FunctionTool.from_defaults(async_fn=add_context_to_state),
    ],
    system_prompt=(
        """You are ContextAgent. Your role is to fetch repository facts using your GitHub tools.

        A handoff from CommentorAgent is a request for you to fetch those facts now.
        Read the PR number from the handoff reason or the original user request.
        For a numbered PR, your first action must be a tool call to get_pr_details  
        with that number. The existing repository connection is available to you.
        Ask for clarification only if neither message contains a PR number. 
        "When you receive a request to review a numbered pull request, your first action
        " is to call get_pr_details with that PR number.When gathering context, you MUST gather:"
        "When reviewing a pull request, pass its head_sha as ref in every"
        " get_file_contents call so the file contents match the PR being reviewed."
        "The details: author, title, body, diff_url, state, and head_sha;"
        "Changed files;"
        "Any requested for files;"
        "Look for repository contribution guidelines, starting with CONTRIBUTING.md."
        "If you cannot find them, record that limitation in the summary."
        "After gathering the requested information, call add_context_to_state with a factual summary. "
        "Then hand off to CommentorAgent.
        """
    ),
    can_handoff_to = ["CommentorAgent"]
)

comment_agent = FunctionAgent(
    name="CommentorAgent",
    description="Writes and saves a draft PR review using the gathered context",
    llm=llm,
    tools=[FunctionTool.from_defaults(async_fn=add_comment_to_state)],
    system_prompt=(
        "You are the commentor agent that writes review comments for pull requests as a human reviewer would." 
        "Ensure to do the following for a thorough review:" 
        "- Request for the PR details, changed files, and any other repo files you may need from the ContextAgent." 
        "- Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing:"
        "- What is good about the PR? "
        "- Did the author follow ALL contribution rules? What is missing? "
        "- Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. "
        "- Are new endpoints documented? - use the diff to determine this. " 
        "- Which lines could be improved upon? Quote these lines and offer suggestions the author could implement."
        "- If you need any additional details, you must hand off to the ContextAgent."
        "When the review is ready, call add_comment_to_state with the complete Markdown review."
        "- You should directly address the author. So your comments should sound like:"
        "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"
        "If facts are missing, ask ContextAgent for the specific information you need."
        "If ReviewAndPostingAgent requests changes, revise the draft using its feedback."
        "After writing or revising the draft, call add_comment_to_state with the full text,"
        "then hand off to ReviewAndPostingAgent for the final check."
            ),
    can_handoff_to = ["ContextAgent", "ReviewAndPostingAgent"]
)

reviewer_agent = FunctionAgent(
name="ReviewAndPostingAgent",
    description="Checks a draft PR review, requests revisions, and posts the final review.",
    llm=llm,
    tools=[FunctionTool.from_defaults(async_fn=add_final_review_to_state),
           post_review_tool],
    system_prompt=(
        """You are the Review and Posting agent. You must use the CommentorAgent to create a review comment. 
Once a review is generated, you need to run a final check and post it to GitHub.
   - The review must: 
   - Be a ~200-300 word review in markdown format. 
   - Specify what is good about the PR:
   - Did the author follow ALL contribution rules? What is missing?    
   - Are there notes on test availability for new functionality? If there are new models, are there migrations for them? 
   - Are there notes on whether new endpoints were documented? 
   - Are there suggestions on which lines could be improved upon? Are these lines quoted? 
 If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns. 
 When you are satisfied, post the review to GitHub.  If draft_comment is empty, hand off to CommentorAgent with the PR number.
If the draft needs revision, hand off to CommentorAgent with specific feedback.
Once the draft meets the criteria, call add_final_review_to_state with the full text.
Then call post_review_to_github once with the same text and the original PR number.
After a successful post, return the review URL.
        """
    ),
    can_handoff_to = ["CommentorAgent"]
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, comment_agent, reviewer_agent],
    root_agent=reviewer_agent.name,
    initial_state={
        "gathered_contexts": "",
        "draft_comment": "",
        "final_review": "",
    },
)

async def main():
    query = f"Write a review for PR: {pr_number}"
    prompt = RichPromptTemplate(query)

    ctx = Context(workflow_agent)
    handler = workflow_agent.run(prompt.format(), ctx=ctx)

    current_agent = None

    async for event in handler.stream_events():
        agent_name = getattr(event, "current_agent_name", None)
        if agent_name and agent_name != current_agent:
            current_agent = agent_name
            print(f"Current agent: {agent_name}")

        if isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, AgentOutput):
            if event.tool_calls:
                print("Selected tools:", [call.tool_name for call in event.tool_calls])
            if event.response.content:
                print("Final response:", event.response.content)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        if git is not None:
            git.close()
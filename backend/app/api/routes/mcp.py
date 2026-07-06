"""MCP HTTP API routes."""

from typing import Annotated, Any, Dict

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.container import get_container
from app.core.database import get_db
from app.mcp.server import MCPServer, TOOLS

router = APIRouter(prefix="/mcp", tags=["mcp"])


class MCPCallRequest(BaseModel):
    name: str
    arguments: Dict[str, Any] = {}


@router.get("/tools")
async def list_mcp_tools():
    return {"tools": TOOLS}


@router.post("/call")
async def call_mcp_tool(
    body: MCPCallRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    container = get_container()
    server = MCPServer(container)
    return await server.call_tool(body.name, body.arguments, db)

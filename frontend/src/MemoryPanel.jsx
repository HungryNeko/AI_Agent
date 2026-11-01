import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw, Trash2 } from "lucide-react";

// The Memory tab of the Data page: the core memory (in every conversation's system prompt) and the long-term memories.
export default function MemoryPanel({ text, request }) {
  const [overview, setOverview] = useState({ core: { text: "", limit: 1200, version: 0 }, memories: [] });
  const [draft, setDraft] = useState("");
  const [versions, setVersions] = useState([]);
  const [newMemory, setNewMemory] = useState("");
  const [status, setStatus] = useState("");

  const load = useCallback(async () => {
    try {
      const data = await request("/api/memory");
      setOverview(data);
      setDraft(data.core.text || "");
      setVersions((await request("/api/memory/core/history")).versions || []);
    } catch (error) {
      setStatus(error.message);
    }
  }, [request]);

  useEffect(() => { load(); }, [load]);

  const act = async (action, done) => {
    try {
      await action();
      setStatus(done);
      await load();
    } catch (error) {
      setStatus(error.message);
    }
  };
  const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const limit = overview.core.limit || 1200;

  return (
    <div className="memoryPanel">
      <div className="fileGroup">{text("核心记忆（每个对话都会带上）", "Core memory (in every conversation)")}</div>
      <textarea value={draft} onChange={(event) => setDraft(event.target.value)} rows={6} />
      <div className="memoryRow">
        <small className={draft.length > limit ? "error" : ""}>{draft.length}/{limit}</small>
        <button className="miniButton" type="button" disabled={draft.length > limit || draft === overview.core.text}
          onClick={() => act(() => request("/api/memory/core", json("PUT", { text: draft })), text("已保存，下个对话生效", "Saved; applies to the next conversation"))}>
          {text("保存", "Save")}
        </button>
        {versions.length > 1 && (
          <select value="" onChange={(event) => event.target.value && act(() => request("/api/memory/core/restore", json("POST", { version: Number(event.target.value) })), text("已恢复", "Restored"))}>
            <option value="">{text("历史版本…", "History…")}</option>
            {versions.map((item) => <option key={item.version} value={item.version}>v{item.version} · {item.updated_by} · {item.updated_at}</option>)}
          </select>
        )}
      </div>
      <div className="fileGroup">{text("长期记忆", "Long-term memories")} ({overview.memories.length})</div>
      <div className="memoryRow">
        <input value={newMemory} onChange={(event) => setNewMemory(event.target.value)} placeholder={text("添加一条记忆", "Add a memory")} />
        <button className="miniButton" type="button" disabled={!newMemory.trim()}
          onClick={() => act(async () => { await request("/api/memory/items", json("POST", { content: newMemory, importance: 6 })); setNewMemory(""); }, text("已添加", "Added"))}>
          {text("添加", "Add")}
        </button>
        <button className="miniButton" type="button" title={text("让模型整理：过期、合并、总结", "Let the model tidy: expire, merge, reflect")}
          onClick={() => act(() => request("/api/memory/maintain", { method: "POST" }), text("已整理", "Tidied"))}>
          <RefreshCw size={14} />
        </button>
      </div>
      <ul className="memoryList">
        {overview.memories.map((memory) => (
          <li key={memory.id}>
            <span className="statusTag">{memory.type.replace("_", " ")}</span>
            <span className="memoryText">{memory.content}</span>
            <small title={text("重要度 / 可信度", "importance / confidence")}>{memory.importance}/{memory.confidence}</small>
            <button className="miniButton dangerMini" type="button" aria-label={text("删除", "Delete")}
              onClick={() => act(() => request(`/api/memory/items/${encodeURIComponent(memory.id)}`, { method: "DELETE" }), text("已删除", "Deleted"))}>
              <Trash2 size={13} />
            </button>
          </li>
        ))}
      </ul>
      {status && <p className="popEmpty">{status}</p>}
    </div>
  );
}

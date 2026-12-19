import React, { useCallback, useEffect, useState } from "react";
import { Download, FileText, Image as ImageIcon, Pencil, X } from "lucide-react";

const IMAGE = /\.(png|jpe?g|gif|webp|svg)$/i;

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function FileRow({ file, apiBase, onEdit, text }) {
  const url = `${apiBase}/api/artifact?path=${encodeURIComponent(file.path)}`;
  return (
    <li className="fileRow">
      {IMAGE.test(file.name) ? <ImageIcon size={14} aria-hidden="true" /> : <FileText size={14} aria-hidden="true" />}
      <a className="fileRowName" href={url} target="_blank" rel="noreferrer" title={file.path}>{file.label}</a>
      <small>{formatSize(file.size)}</small>
      {file.text && <button className="miniButton" type="button" title={text("编辑", "Edit")} onClick={() => onEdit(file)}><Pencil size={13} /></button>}
      <a className="miniButton" href={`${url}&download=true`} download={file.name} title={text("下载", "Download")}><Download size={13} /></a>
    </li>
  );
}

function FileGroups({ files, apiBase, onEdit, text }) {
  const groups = [
    ["upload", text("上传的文件", "Uploaded")],
    ["generated", text("生成的文件", "Generated")],
    ["workspace", text("工作区", "Workspace")],
  ];
  return groups.map(([kind, title]) => {
    const rows = files.filter((file) => file.kind === kind);
    if (rows.length === 0) return null;
    return (
      <div key={kind} className="fileGroupBlock">
        <div className="fileGroup">{title} ({rows.length})</div>
        <ul className="fileRows">{rows.map((file) => <FileRow key={file.path} file={file} apiBase={apiBase} onEdit={onEdit} text={text} />)}</ul>
      </div>
    );
  });
}

function EditorDialog({ file, request, text, onClose }) {
  const [content, setContent] = useState(null);
  const [saved, setSaved] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    request(`/api/files/content?path=${encodeURIComponent(file.path)}`).then((data) => { setContent(data.content); setSaved(data.content); }).catch((problem) => setError(problem.message));
  }, [file.path, request]);
  async function save() {
    setError("");
    try {
      await request("/api/files/content", { method: "PUT", body: { path: file.path, content } });
      setSaved(content);
    } catch (problem) {
      setError(problem.message);
    }
  }
  return (
    <div className="questionBackdrop">
      <section className="questionDialog fileEditorDialog" role="dialog" aria-label={file.name}>
        <header className="questionHeader">
          <div><span>{text("编辑文件", "EDIT FILE")}</span><h2>{file.name}</h2></div>
          <div className="questionHeaderActions"><button className="iconButton neutral" type="button" onClick={onClose} title={text("关闭", "Close")}><X size={17} /></button></div>
        </header>
        {content === null ? <p className="questionText">{error || text("读取中…", "Loading…")}</p> : (
          <>
            <textarea className="fileEditorText" value={content} onChange={(event) => setContent(event.target.value)} spellCheck={false} />
            {error && <p className="notice error">{error}</p>}
            <div className="questionActions">
              <small>{content === saved ? text("已保存", "Saved") : text("有未保存的修改", "Unsaved changes")}</small>
              <button className="primaryButton" type="button" disabled={content === saved} onClick={save}>{text("保存", "Save")}</button>
            </div>
          </>
        )}
      </section>
    </div>
  );
}

// The Files sidebar of the chat: this conversation's uploads and generated files, and the files of the other conversations.
export default function FilesPane({ conversationId, refreshKey, apiBase, request, text, onCount, onOpenConversation }) {
  const [files, setFiles] = useState([]);
  const [others, setOthers] = useState([]);
  const [expanded, setExpanded] = useState({});
  const [editing, setEditing] = useState(null);

  const load = useCallback(async () => {
    try {
      setFiles(conversationId ? (await request(`/api/files/conversation/${encodeURIComponent(conversationId)}`)).files : []);
      setOthers((await request("/api/files/conversations")).conversations);
    } catch {
      /* the sidebar is optional: a failed refresh just keeps what it shows */
    }
  }, [conversationId, request]);

  useEffect(() => { setExpanded({}); }, [conversationId]);
  useEffect(() => { load(); }, [load, refreshKey]);
  useEffect(() => { onCount?.(files.length); }, [files.length, onCount]);

  async function toggle(id) {
    if (expanded[id]) {
      setExpanded((current) => ({ ...current, [id]: null }));
      return;
    }
    const data = await request(`/api/files/conversation/${encodeURIComponent(id)}`);
    setExpanded((current) => ({ ...current, [id]: data.files }));
  }

  const otherList = others.filter((item) => item.conversation_id !== conversationId);
  return (
    <div className="filesPanel">
      <div className="paneHeader"><h2>{text("文件", "Files")}</h2></div>
      {files.length === 0 ? <p className="popEmpty">{text("这个对话还没有上传或生成的文件。", "No uploaded or generated files in this conversation yet.")}</p> : <FileGroups files={files} apiBase={apiBase} onEdit={setEditing} text={text} />}
      {otherList.length > 0 && (
        <>
          <div className="fileGroup">{text("其他对话的文件", "Files of other conversations")}</div>
          <ul className="fileRows">
            {otherList.map((item) => (
              <li key={item.conversation_id} className="otherConversation">
                <button className="quietButton" type="button" onClick={() => toggle(item.conversation_id)}>
                  <span className="otherTitle">{item.title || item.conversation_id}</span>
                  <small>{item.count} · {formatSize(item.size)}</small>
                </button>
                {expanded[item.conversation_id] && (
                  <div className="otherFiles">
                    <button className="quietButton openConversation" type="button" onClick={() => onOpenConversation?.(item.conversation_id)}>{text("打开这个对话", "Open conversation")}</button>
                    <FileGroups files={expanded[item.conversation_id]} apiBase={apiBase} onEdit={setEditing} text={text} />
                  </div>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
      {editing && <EditorDialog file={editing} request={request} text={text} onClose={() => { setEditing(null); load(); }} />}
    </div>
  );
}

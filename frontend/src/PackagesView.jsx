import React, { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowUpCircle, Plus, RefreshCw, Trash2 } from "lucide-react";

const json = (method, body) => ({ method, body });

function formatSize(bytes) {
  if (bytes === null || bytes === undefined) return "?";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
}

// The Libraries page: Python environments, the libraries in one, installs with a size preview, and the package mirror.
export default function PackagesView({ text, request }) {
  const [info, setInfo] = useState({ active: "system", environments: [], mirror: {}, presets: {} });
  const [selected, setSelected] = useState("system");
  const [packages, setPackages] = useState([]);
  const [outdated, setOutdated] = useState({});
  const [filter, setFilter] = useState("");
  const [requirements, setRequirements] = useState("");
  const [preview, setPreview] = useState(null);
  const [newEnv, setNewEnv] = useState({ name: "", shared: true });
  const [mirror, setMirror] = useState({ preset: "pypi", index_url: "", extra_index_url: "", trusted_host: "" });
  const [busy, setBusy] = useState("");
  const [status, setStatus] = useState("");

  const env = info.environments.find((item) => item.name === selected);
  const writable = env?.kind === "venv";

  const loadOverview = useCallback(async () => {
    const data = await request("/api/packages");
    setInfo(data);
    setMirror({ preset: data.mirror.preset || "pypi", index_url: data.mirror.index_url || "", extra_index_url: data.mirror.extra_index_url || "", trusted_host: data.mirror.trusted_host || "" });
    return data;
  }, [request]);

  const loadPackages = useCallback(async (name) => {
    setPackages([]);
    setOutdated({});
    try {
      setPackages((await request(`/api/packages/envs/${encodeURIComponent(name)}/packages`)).packages || []);
    } catch (error) {
      setStatus(error.message);
    }
  }, [request]);

  useEffect(() => {
    loadOverview().then((data) => setSelected(data.active)).catch((error) => setStatus(error.message));
  }, [loadOverview]);
  useEffect(() => { loadPackages(selected); setPreview(null); }, [selected, loadPackages]);

  const run = async (name, action, done) => {
    setBusy(name);
    setStatus("");
    try {
      const result = await action();
      setStatus(done ? done(result) : "");
      return result;
    } catch (error) {
      setStatus(error.message);
      return null;
    } finally {
      setBusy("");
    }
  };

  const requirementList = () => requirements.split(/[\n,]+/).map((item) => item.trim()).filter(Boolean);
  const base = `/api/packages/envs/${encodeURIComponent(selected)}`;
  const shown = useMemo(() => packages.filter((item) => item.name.toLowerCase().includes(filter.trim().toLowerCase())), [packages, filter]);

  async function previewInstall() {
    const plan = await run("plan", () => request(`${base}/plan`, json("POST", { requirements: requirementList() })));
    if (plan) setPreview(plan);
  }

  async function confirmInstall() {
    const result = await run("install", () => request(`${base}/install`, json("POST", { requirements: requirementList() })), (data) => data.output);
    if (result) {
      setPreview(null);
      if (result.ok) setRequirements("");
      await loadPackages(selected);
    }
  }

  async function removePackage(name) {
    if (!window.confirm(text(`卸载 ${name}？`, `Uninstall ${name}?`))) return;
    await run(`rm-${name}`, () => request(`${base}/uninstall`, json("POST", { names: [name] })), (data) => data.output);
    await loadPackages(selected);
  }

  async function upgradePackage(name) {
    const plan = await run(`up-${name}`, () => request(`${base}/plan`, json("POST", { requirements: [name], upgrade: true })));
    if (!plan) return;
    const lines = plan.packages.map((item) => `${item.name} ${item.version} (${formatSize(item.size)})`).join("\n");
    if (!window.confirm(`${text("升级以下库？预计下载", "Upgrade these? Estimated download")} ${formatSize(plan.total_bytes)}\n\n${lines}`)) return;
    await run(`up-${name}`, () => request(`${base}/install`, json("POST", { requirements: [name], upgrade: true })), (data) => data.output);
    await loadPackages(selected);
  }

  async function checkOutdated() {
    const data = await run("outdated", () => request(`${base}/outdated`), (result) => text(`${result.outdated.length} 个库有新版本`, `${result.outdated.length} libraries have a newer version`));
    if (data) setOutdated(Object.fromEntries(data.outdated.map((item) => [item.name.toLowerCase(), item.latest_version])));
  }

  return (
    <section className="systemLayout">
      <div className="systemPanel packagesPage">
        <h2>{text("Python 环境与库", "Python environments and libraries")}</h2>
        <p className="muted">{text("模型运行 python 和 shell 时使用「使用中」的环境。后端自带环境只读：先新建一个环境再装库。模型要装库时会弹出批准窗口，并显示预估大小。", "Python code and shell commands run in the active environment. The backend's own environment is read-only: create an environment first. When the agent wants a library, you get an approval dialog with the estimated size.")}</p>

        <h3>{text("环境", "Environments")}</h3>
        <ul className="packageList">
          {info.environments.map((item) => (
            <li key={item.name} className={item.name === selected ? "isSelected" : ""}>
              <button className="quietButton" type="button" onClick={() => setSelected(item.name)}>
                <b>{item.name}</b> <small>Python {item.python || "?"}{item.kind === "system" ? text(" · 后端自带（只读）", " · backend's own (read-only)") : item.system_site_packages ? text(" · 含后端自带库", " · sees backend libraries") : ""}</small>
              </button>
              {item.active ? <span className="statusTag">{text("使用中", "active")}</span> : (
                <button className="miniButton" type="button" disabled={Boolean(busy)} onClick={() => run("use", () => request("/api/packages/active", json("PUT", { name: item.name })), () => text(`已切换到 ${item.name}`, `Now using ${item.name}`)).then(loadOverview)}>{text("设为使用", "Use")}</button>
              )}
              {item.kind === "venv" && (
                <button className="miniButton dangerMini" type="button" aria-label={text("删除环境", "Delete environment")} disabled={Boolean(busy)}
                  onClick={() => window.confirm(text(`删除环境 ${item.name} 及其所有库？`, `Delete the environment ${item.name} and all its libraries?`)) && run("delenv", () => request(`/api/packages/envs/${encodeURIComponent(item.name)}`, { method: "DELETE" }), () => text("已删除", "Deleted")).then(async () => { const data = await loadOverview(); setSelected(data.active); })}>
                  <Trash2 size={13} />
                </button>
              )}
            </li>
          ))}
        </ul>
        <div className="packageRow">
          <input value={newEnv.name} onChange={(event) => setNewEnv({ ...newEnv, name: event.target.value })} placeholder={text("新环境名称，如 work", "New environment name, e.g. work")} />
          <label className="checkLine"><input type="checkbox" checked={newEnv.shared} onChange={(event) => setNewEnv({ ...newEnv, shared: event.target.checked })} /><span>{text("含后端自带库（推荐）", "Include backend libraries (recommended)")}</span></label>
          <button className="primaryButton" type="button" disabled={!newEnv.name.trim() || Boolean(busy)} onClick={() => run("create", () => request("/api/packages/envs", json("POST", { name: newEnv.name.trim(), system_site_packages: newEnv.shared })), () => text("环境已创建", "Environment created")).then(async (ok) => { if (ok) { setNewEnv({ name: "", shared: true }); setSelected(newEnv.name.trim()); await loadOverview(); } })}>
            <Plus size={15} /><span>{text("新建", "Create")}</span>
          </button>
        </div>

        <h3>{text("镜像", "Mirror")}</h3>
        <div className="packageRow">
          <select value={mirror.preset} onChange={(event) => setMirror({ ...mirror, preset: event.target.value })}>
            {Object.entries(info.presets).map(([key, item]) => <option key={key} value={key}>{item.label}</option>)}
            <option value="custom">{text("自定义", "Custom")}</option>
          </select>
          {mirror.preset === "custom" && (
            <>
              <input value={mirror.index_url} onChange={(event) => setMirror({ ...mirror, index_url: event.target.value })} placeholder="https://…/simple" />
              <input value={mirror.trusted_host} onChange={(event) => setMirror({ ...mirror, trusted_host: event.target.value })} placeholder={text("信任主机（可选）", "Trusted host (optional)")} />
            </>
          )}
          <button className="secondaryButton" type="button" disabled={Boolean(busy)} onClick={() => run("mirror", () => request("/api/packages/mirror", json("PUT", mirror)), () => text("镜像已保存", "Mirror saved")).then(loadOverview)}>{text("保存", "Save")}</button>
        </div>

        <h3>{text(`「${selected}」中的库`, `Libraries in "${selected}"`)} <small>({packages.length})</small></h3>
        {!writable && <p className="notice warn">{text("这个环境只读，新建一个环境后才能安装、升级或卸载。", "This environment is read-only: create an environment to install, upgrade or remove libraries.")}</p>}
        {writable && (
          <div className="packageInstall">
            <textarea rows={3} value={requirements} onChange={(event) => { setRequirements(event.target.value); setPreview(null); }} placeholder={text("要安装的库，每行一个或用逗号分隔，可带版本，如 pandas>=2", "Libraries to install, one per line or comma-separated, versions allowed, e.g. pandas>=2")} />
            <button className="secondaryButton" type="button" disabled={!requirementList().length || Boolean(busy)} onClick={previewInstall}>{busy === "plan" ? text("计算中…", "Working…") : text("预估大小", "Estimate size")}</button>
            {preview && (
              <div className="packagePreview">
                {preview.nothing_to_do ? <p>{text("已经全部安装。", "Everything is already installed.")}</p> : (
                  <>
                    <table>
                      <tbody>
                        {preview.packages.map((item) => <tr key={item.name}><td>{item.name} {item.version}{item.requested ? "" : text("（依赖）", " (dependency)")}</td><td>{formatSize(item.size)}</td></tr>)}
                      </tbody>
                    </table>
                    <p><b>{text("预计下载", "Estimated download")} {formatSize(preview.total_bytes)}</b>{preview.unknown ? text(`，另有 ${preview.unknown} 个大小未知`, `, ${preview.unknown} of unknown size`) : ""} · {text("安装后约占", "about")} {formatSize(preview.installed_bytes)} {text("磁盘", "on disk")}</p>
                    <button className="primaryButton" type="button" disabled={Boolean(busy)} onClick={confirmInstall}>{busy === "install" ? text("安装中…", "Installing…") : text("确认安装", "Install")}</button>
                  </>
                )}
              </div>
            )}
          </div>
        )}
        <div className="packageRow">
          <input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder={text("筛选已安装的库", "Filter installed libraries")} />
          {writable && <button className="quietButton" type="button" disabled={Boolean(busy)} onClick={checkOutdated}><RefreshCw size={14} /><span>{text("检查更新", "Check for updates")}</span></button>}
        </div>
        <ul className="packageList">
          {shown.map((item) => {
            const latest = outdated[item.name.toLowerCase()];
            return (
              <li key={item.name}>
                <span className="packageName">{item.name} <small>{item.version}{latest ? ` → ${latest}` : ""}</small></span>
                {writable && latest && <button className="miniButton" type="button" disabled={Boolean(busy)} title={text("升级", "Upgrade")} onClick={() => upgradePackage(item.name)}><ArrowUpCircle size={14} /></button>}
                {writable && <button className="miniButton dangerMini" type="button" disabled={Boolean(busy)} title={text("卸载", "Uninstall")} onClick={() => removePackage(item.name)}><Trash2 size={13} /></button>}
              </li>
            );
          })}
        </ul>
        {status && <p className="notice packageStatus">{status}</p>}
      </div>
    </section>
  );
}

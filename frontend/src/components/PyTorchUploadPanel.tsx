import { ArrowRight, Check, FileCode2, LoaderCircle, X } from 'lucide-react';
import { useId, useState } from 'react';
import { Link } from 'react-router-dom';

import { formatBytes } from '../lib/format';
import type { UploadState } from './UploadPanel';

interface PyTorchUploadPanelProps {
  state: UploadState;
  onUpload: (
    code: File,
    name: string,
    version: string,
    config: File | null,
    weights: File | null,
  ) => Promise<boolean>;
}

const FILE_LIMIT_BYTES = 128 * 1024 * 1024;

function fileInputLabel(file: File | null, fallback: string): string {
  return file ? `${file.name} · ${formatBytes(file.size)}` : fallback;
}

export function PyTorchUploadPanel({ state, onUpload }: PyTorchUploadPanelProps) {
  const inputId = useId();
  const [code, setCode] = useState<File | null>(null);
  const [config, setConfig] = useState<File | null>(null);
  const [weights, setWeights] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [version, setVersion] = useState('v1');
  const [localError, setLocalError] = useState<string | null>(null);
  const busy = state.phase === 'uploading' || state.phase === 'parsing';

  function chooseCode(next: File | null) {
    if (!next) return;
    if (!next.name.toLowerCase().endsWith('.py')) {
      setLocalError('模型代码必须是 .py 文件。');
      return;
    }
    if (next.size === 0) {
      setLocalError('这个模型代码文件是空的，请重新选择。');
      return;
    }
    if (next.size > FILE_LIMIT_BYTES) {
      setLocalError('文件超过 128 MB 默认上传上限。');
      return;
    }
    setLocalError(null);
    setCode(next);
    if (!name.trim()) setName(next.name.replace(/\.py$/i, ''));
  }

  function chooseConfig(next: File | null) {
    if (!next) return;
    if (!next.name.toLowerCase().endsWith('.json')) {
      setLocalError('配置文件必须是 .json 文件。');
      return;
    }
    setLocalError(null);
    setConfig(next);
  }

  function chooseWeights(next: File | null) {
    if (!next) return;
    const lower = next.name.toLowerCase();
    if (!lower.endsWith('.safetensors') && !lower.endsWith('.pt')) {
      setLocalError('权重仅支持 .safetensors 或 .pt 文件。');
      return;
    }
    setLocalError(null);
    setWeights(next);
    if (!code) {
      setLocalError(
        '检测到权重文件。请补充模型代码 .py（可选 config.json）；只有权重无法确定网络架构。',
      );
    }
  }

  async function handleSubmit() {
    if (busy) return;
    if (!code) {
      setLocalError(
        weights
          ? '已选择权重，但还需要模型代码 .py 与可选的 config.json。'
          : '请先选择 PyTorch 模型代码 .py。',
      );
      return;
    }
    setLocalError(null);
    const ok = await onUpload(
      code,
      name.trim() || code.name.replace(/\.py$/i, ''),
      version.trim() || 'v1',
      config,
      weights,
    );
    if (ok) {
      setCode(null);
      setConfig(null);
      setWeights(null);
      setName('');
      setVersion('v1');
    }
  }

  const showFeedback =
    state.phase !== 'idle' &&
    (busy || state.filename === code?.name || (!code && state.filename !== undefined));

  return (
    <section
      className="nv-panel upload-panel pytorch-upload"
      aria-labelledby="pytorch-upload-title"
    >
      <div className="upload-panel__heading">
        <div>
          <span className="nv-kicker">
            <i />
            IMPORT · PYTORCH / SAFETENSORS
          </span>
          <h2 id="pytorch-upload-title">导入 PyTorch</h2>
        </div>
        <span className="upload-panel__format">.PY</span>
      </div>
      <p className="upload-panel__lead">
        模型代码、配置与权重分开保存；FX 图、模块树与源码行号在隔离 worker 中解析。
      </p>

      <div className="pytorch-files">
        <label className="pytorch-file pytorch-file--primary" htmlFor={`${inputId}-code`}>
          <span className="pytorch-file__icon">
            <FileCode2 size={19} />
          </span>
          <span className="pytorch-file__copy">
            <strong>
              模型代码 <em>必需 .py</em>
            </strong>
            <span>{fileInputLabel(code, 'build_model() 或唯一 nn.Module 子类')}</span>
          </span>
          <input
            id={`${inputId}-code`}
            type="file"
            accept=".py,text/x-python"
            aria-label="PyTorch 模型代码"
            disabled={busy}
            onChange={(event) => {
              chooseCode(event.target.files?.[0] ?? null);
              event.target.value = '';
            }}
          />
        </label>

        <div className="pytorch-file-row">
          <label className="pytorch-file" htmlFor={`${inputId}-config`}>
            <span className="pytorch-file__copy">
              <strong>
                配置文件 <em>可选 .json</em>
              </strong>
              <span>{fileInputLabel(config, '传给 build_model(config)')}</span>
            </span>
            <input
              id={`${inputId}-config`}
              type="file"
              accept=".json,application/json"
              aria-label="PyTorch 配置文件"
              disabled={busy}
              onChange={(event) => {
                chooseConfig(event.target.files?.[0] ?? null);
                event.target.value = '';
              }}
            />
          </label>
          <label className="pytorch-file" htmlFor={`${inputId}-weights`}>
            <span className="pytorch-file__copy">
              <strong>
                权重 <em>可选 .safetensors / .pt</em>
              </strong>
              <span>{fileInputLabel(weights, 'weights_only state_dict')}</span>
            </span>
            <input
              id={`${inputId}-weights`}
              type="file"
              accept=".safetensors,.pt"
              aria-label="PyTorch 权重文件"
              disabled={busy}
              onChange={(event) => {
                chooseWeights(event.target.files?.[0] ?? null);
                event.target.value = '';
              }}
            />
          </label>
        </div>
      </div>

      {weights && !code && (
        <p className="upload-message upload-message--warning" role="status">
          只有权重文件无法确定架构。请补充 model.py（可选 config.json）。
        </p>
      )}

      <div className="upload-fields">
        <label className="field">
          <span>模型名称</span>
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="例如 TinyTextModel"
            maxLength={120}
            disabled={busy}
          />
        </label>
        <label className="field field--version">
          <span>版本</span>
          <input
            value={version}
            onChange={(event) => setVersion(event.target.value)}
            placeholder="v1"
            maxLength={40}
            disabled={busy}
          />
        </label>
      </div>

      {localError && (
        <p className="upload-message upload-message--error" role="alert">
          {localError}
        </p>
      )}

      <button
        type="button"
        className="nv-button nv-button--primary upload-submit"
        onClick={() => void handleSubmit()}
        disabled={!code || busy}
      >
        {busy ? (
          <>
            <LoaderCircle size={17} className="spin" />
            {state.phase === 'uploading' ? '正在上传…' : '正在解析结构…'}
          </>
        ) : (
          <>
            上传并解析 PyTorch
            <ArrowRight size={17} />
          </>
        )}
      </button>

      {showFeedback && (
        <div
          className={`upload-feedback upload-feedback--${state.phase}`}
          role={state.phase === 'error' ? 'alert' : 'status'}
          aria-live="polite"
        >
          <span className="upload-feedback__icon">
            {state.phase === 'success' && <Check size={15} />}
            {state.phase === 'error' && <X size={15} />}
            {busy && <LoaderCircle size={15} className="spin" />}
          </span>
          <div className="upload-feedback__copy">
            <strong>
              {state.phase === 'uploading' && '上传中'}
              {state.phase === 'parsing' && '解析中'}
              {state.phase === 'success' && '模型已就绪'}
              {state.phase === 'error' && '导入未完成'}
            </strong>
            <span>
              {state.phase === 'uploading' && `正在传输 ${state.filename ?? '模型文件'}。`}
              {state.phase === 'parsing' && '正在运行 FX 符号化并重建模块树…'}
              {state.phase === 'success' && '已生成可交互的结构视图。'}
              {state.phase === 'error' && (state.message ?? '请检查文件后重试。')}
            </span>
            {state.phase === 'success' && state.modelId && (
              <Link to={`/models/${state.modelId}`} className="upload-feedback__link">
                打开结构 <ArrowRight size={13} />
              </Link>
            )}
          </div>
        </div>
      )}

      <p className="upload-panel__note">
        <span className="nv-inline-dot" />
        上传的 Python 只在独立 worker 子进程执行，API 进程不会 import 它。 .pt 仅按 weights_only
        读取；无代码的权重包会提示补充架构或配置。
      </p>
    </section>
  );
}

import { ArrowRight, Check, FileText, LoaderCircle, Upload, X } from 'lucide-react';
import { useRef, useState, type DragEvent } from 'react';
import { Link } from 'react-router-dom';

import { formatBytes } from '../lib/format';

export type UploadPhase = 'idle' | 'uploading' | 'parsing' | 'success' | 'error';

export interface UploadState {
  phase: UploadPhase;
  filename?: string;
  modelId?: string;
  message?: string;
}

interface UploadPanelProps {
  state: UploadState;
  onUpload: (file: File, name: string, version: string) => Promise<boolean>;
}

const UPLOAD_LIMIT_BYTES = 128 * 1024 * 1024;

export function UploadPanel({ state, onUpload }: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [version, setVersion] = useState('v1');
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const busy = state.phase === 'uploading' || state.phase === 'parsing';

  const showFeedback =
    state.phase !== 'idle' &&
    (busy || state.filename === file?.name || (!file && state.filename !== undefined));

  function chooseFile(next: File | null) {
    if (!next) return;
    if (!next.name.toLowerCase().endsWith('.onnx')) {
      setLocalError('ONNX 导入只接受 .onnx 文件；PyTorch 请切换到 PyTorch / Safetensors 页签。');
      return;
    }
    if (next.size === 0) {
      setLocalError('这个文件是空的，请重新选择。');
      return;
    }
    if (next.size > UPLOAD_LIMIT_BYTES) {
      setLocalError('文件超过 128 MB 默认上传上限。');
      return;
    }
    setLocalError(null);
    setFile(next);
    if (!name.trim()) setName(next.name.replace(/\.onnx$/i, ''));
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    if (busy) return;
    chooseFile(event.dataTransfer.files?.[0] ?? null);
  }

  async function handleSubmit() {
    if (busy) return;
    if (!file) {
      setLocalError('请先选择一个 .onnx 文件。');
      return;
    }
    setLocalError(null);
    const ok = await onUpload(
      file,
      name.trim() || file.name.replace(/\.onnx$/i, ''),
      version.trim() || 'v1',
    );
    if (ok) {
      setFile(null);
      setName('');
      setVersion('v1');
    }
  }

  function clearSelection() {
    if (busy) return;
    setFile(null);
    setName('');
    setVersion('v1');
    setLocalError(null);
  }

  return (
    <section className="nv-panel upload-panel" aria-labelledby="upload-title">
      <div className="upload-panel__heading">
        <div>
          <span className="nv-kicker">
            <i />
            IMPORT · ONNX
          </span>
          <h2 id="upload-title">导入模型</h2>
        </div>
        <span className="upload-panel__format">.ONNX</span>
      </div>
      <p className="upload-panel__lead">
        选择或拖入 ONNX 文件，自动解析计算图、模块层级与张量签名。
      </p>

      <div
        className={`drop-zone ${dragging ? 'is-dragging' : ''} ${file ? 'has-file' : ''}`}
        onDragOver={(event) => {
          event.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => {
          if (!busy && !file) inputRef.current?.click();
        }}
        role="button"
        tabIndex={0}
        aria-label="选择或拖放 ONNX 文件"
        onKeyDown={(event) => {
          if ((event.key === 'Enter' || event.key === ' ') && !busy && !file) {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".onnx,application/octet-stream"
          hidden
          onChange={(event) => {
            chooseFile(event.target.files?.[0] ?? null);
            event.target.value = '';
          }}
        />
        {file ? (
          <div className="file-ticket">
            <span className="file-ticket__icon">
              <FileText size={20} />
            </span>
            <span className="file-ticket__copy">
              <strong title={file.name}>{file.name}</strong>
              <span>{formatBytes(file.size)} · 等待导入</span>
            </span>
            <button
              type="button"
              className="nv-icon-button nv-icon-button--quiet"
              onClick={(event) => {
                event.stopPropagation();
                clearSelection();
              }}
              aria-label="移除已选择的文件"
              disabled={busy}
            >
              <X size={15} />
            </button>
          </div>
        ) : (
          <>
            <span className="drop-zone__glyph">
              <Upload size={21} />
            </span>
            <div>
              <strong>拖入 ONNX 文件</strong>
              <span>
                或 <u>点击选择</u> · 最大 128 MB
              </span>
            </div>
          </>
        )}
      </div>

      <div className="upload-fields">
        <label className="field">
          <span>模型名称</span>
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="例如 ReactionT5"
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
        disabled={!file || busy}
      >
        {busy ? (
          <>
            <LoaderCircle size={17} className="spin" />
            {state.phase === 'uploading' ? '正在上传…' : '正在解析结构…'}
          </>
        ) : (
          <>
            上传并开始解析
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
              {state.phase === 'uploading' &&
                `正在传输 ${state.filename ?? '模型文件'} 到本地服务。`}
              {state.phase === 'parsing' &&
                `正在把 ${state.filename ?? '文件'} 转换为统一 Model IR。`}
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
        文件在独立子进程中解析；不会执行上传的 Python 代码。
      </p>
    </section>
  );
}

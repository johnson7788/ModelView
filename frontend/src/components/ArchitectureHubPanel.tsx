import {
  ArrowRight,
  CircleAlert,
  CloudDownload,
  Globe2,
  LoaderCircle,
  ShieldCheck,
} from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';

import { importHubArchitecture, toErrorMessage } from '../lib/api';

type HubProviderChoice = 'auto' | 'huggingface' | 'modelscope';

const SAMPLE_URL = 'https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214';

export function ArchitectureHubPanel() {
  const navigate = useNavigate();
  const [reference, setReference] = useState('');
  const [provider, setProvider] = useState<HubProviderChoice>('auto');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = reference.trim();
    if (!value || busy) return;
    setBusy(true);
    setError(null);
    try {
      const record = await importHubArchitecture(value, provider);
      navigate(`/models/${encodeURIComponent(record.id)}`);
    } catch (caught) {
      setError(toErrorMessage(caught));
      setBusy(false);
    }
  }

  return (
    <section
      className="nv-panel upload-panel architecture-hub-panel"
      aria-labelledby="architecture-hub-title"
      data-hub-import-panel="true"
    >
      <div className="upload-panel__heading">
        <div>
          <span className="nv-kicker">
            <i />
            ARCHITECTURE ONLY · CONFIG DERIVED
          </span>
          <h2 id="architecture-hub-title">ModelScope 或 Hugging Face 导入</h2>
        </div>
        <span className="upload-panel__format">CONFIG → IR</span>
      </div>
      <p className="upload-panel__lead">
        粘贴模型仓库链接或 repo id。只读取 <code>config.json</code> 和可选权重索引，
        生成有来源标记的逻辑模块图，不下载 safetensors 权重。
      </p>

      <form className="architecture-hub-panel__form" onSubmit={handleSubmit}>
        <div className="upload-fields">
          <label className="field architecture-hub-panel__reference">
            <span>模型仓库链接或 repo id</span>
            <input
              value={reference}
              onChange={(event) => setReference(event.target.value)}
              placeholder="https://huggingface.co/… 或 owner/model"
              aria-label="模型仓库链接或 repo id"
              spellCheck={false}
              autoComplete="off"
              disabled={busy}
            />
          </label>
          <label className="field field--version">
            <span>仓库来源</span>
            <select
              value={provider}
              onChange={(event) => setProvider(event.target.value as HubProviderChoice)}
              aria-label="仓库来源"
              disabled={busy}
            >
              <option value="auto">自动识别</option>
              <option value="huggingface">Hugging Face</option>
              <option value="modelscope">ModelScope</option>
            </select>
          </label>
        </div>

        <div className="architecture-hub-panel__sample">
          <span>支持 DeepSeek / LLaMA / Qwen / MoE 等 Transformer 配置。</span>
          <button
            type="button"
            onClick={() => {
              setProvider('modelscope');
              setReference(SAMPLE_URL);
              setError(null);
            }}
            disabled={busy}
          >
            填入 ModelScope 示例
          </button>
        </div>

        {error && (
          <p className="upload-message upload-message--error" role="alert">
            <CircleAlert size={13} /> {error}
          </p>
        )}

        <button
          type="submit"
          className="nv-button nv-button--primary upload-submit"
          disabled={!reference.trim() || busy}
        >
          {busy ? (
            <>
              <LoaderCircle size={17} className="spin" /> 正在读取配置与索引…
            </>
          ) : (
            <>
              <CloudDownload size={17} /> 生成配置推导图 <ArrowRight size={16} />
            </>
          )}
        </button>
      </form>

      <div className="architecture-hub-panel__sources" aria-label="支持的仓库来源">
        <span>
          <Globe2 size={12} /> Hugging Face
        </span>
        <span>·</span>
        <span>ModelScope</span>
      </div>
      <p className="architecture-hub-panel__note">
        <ShieldCheck size={13} />
        只生成逻辑结构，不执行远程代码；不会下载模型权重。需要真实前向 Trace 时，请另导入 PyTorch
        可执行模型。
      </p>
    </section>
  );
}

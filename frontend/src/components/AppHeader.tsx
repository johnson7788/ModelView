import { ArrowUpRight } from 'lucide-react';
import { Link, NavLink } from 'react-router-dom';

import { BrandMark } from './BrandMark';

export function AppHeader() {
  return (
    <header className="app-header">
      <Link to="/library" className="brand" aria-label="ModelView Studio 模型库">
        <BrandMark />
        <span className="brand__word">
          MODELVIEW <span>STUDIO</span>
        </span>
      </Link>

      <div className="app-header__center" aria-hidden="true">
        <span>AI 模型结构观测台</span>
        <span className="app-header__rule" />
        <span className="app-header__tiny">STRUCTURE / INTERACTION / TRACE</span>
      </div>

      <nav className="app-header__nav" aria-label="主导航">
        <NavLink
          to="/library"
          className={({ isActive }) => `header-link ${isActive ? 'is-active' : ''}`}
        >
          模型库
        </NavLink>
        <span className="version-tag">
          V0.1 <span>ONNX</span>
        </span>
        <a
          className="header-icon-link"
          href="https://onnx.ai"
          target="_blank"
          rel="noreferrer"
          aria-label="ONNX 官方网站"
        >
          <ArrowUpRight size={16} />
        </a>
      </nav>
    </header>
  );
}

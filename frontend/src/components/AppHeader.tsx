import {
  ChartNoAxesColumnIncreasing,
  CircleHelp,
  GitCompareArrows,
  Moon,
  Network,
  Search,
  Sun,
} from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';

import { BrandMark } from './BrandMark';
import { useThemeStore } from '../stores/themeStore';

export function AppHeader() {
  const location = useLocation();
  const navigate = useNavigate();
  const [query, setQuery] = useState('');
  const [notice, setNotice] = useState<string | null>(null);
  const theme = useThemeStore((state) => state.theme);
  const toggleTheme = useThemeStore((state) => state.toggleTheme);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 2200);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const exploreActive =
    location.pathname === '/library' || location.pathname.startsWith('/models/');
  const compareActive = location.pathname === '/compare';

  function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = query.trim();
    if (location.pathname.startsWith('/models/')) {
      navigate(value ? `${location.pathname}?q=${encodeURIComponent(value)}` : location.pathname);
      return;
    }
    navigate(value ? `/library?q=${encodeURIComponent(value)}` : '/library');
  }

  function showUpcoming(label: string) {
    setNotice(`${label}将在后续版本开放`);
  }

  return (
    <header className="nv-header">
      <Link to="/library" className="nv-brand" aria-label="ModelView Studio 模型库">
        <span className="nv-brand__mark">
          <BrandMark />
        </span>
        <span className="nv-brand__name">ModelView Studio</span>
      </Link>

      <nav className="nv-nav" aria-label="主导航">
        <Link
          to="/library"
          className={`nv-nav__item ${exploreActive ? 'is-active' : ''}`}
          aria-current={exploreActive ? 'page' : undefined}
        >
          <Network size={17} strokeWidth={2} />
          模型探索
        </Link>
        <Link
          to="/compare"
          className={`nv-nav__item ${compareActive ? 'is-active' : ''}`}
          aria-current={compareActive ? 'page' : undefined}
          title="同时对比两个模型或版本"
        >
          <GitCompareArrows size={17} strokeWidth={2} />
          模型对比
        </Link>
        <button
          type="button"
          className="nv-nav__item"
          onClick={() => showUpcoming('分析报告')}
          title="分析报告将在 V0.6 开放"
        >
          <ChartNoAxesColumnIncreasing size={17} strokeWidth={2} />
          分析报告
        </button>
      </nav>

      <form className="nv-search" role="search" onSubmit={handleSearch}>
        <Search size={16} aria-hidden="true" />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="搜索模型、模块或功能..."
          aria-label="全局搜索"
          spellCheck={false}
        />
      </form>

      <div className="nv-header__actions">
        <button
          type="button"
          className="nv-header__icon"
          aria-label={theme === 'dark' ? '切换到浅色主题' : '切换到深色主题'}
          title={theme === 'dark' ? '切换到浅色主题' : '切换到深色主题'}
          aria-pressed={theme === 'light'}
          onClick={() => {
            toggleTheme();
            setNotice(theme === 'dark' ? '已切换到浅色主题' : '已切换到深色主题');
          }}
        >
          {theme === 'dark' ? <Sun size={19} /> : <Moon size={19} />}
        </button>
        <button
          type="button"
          className="nv-header__icon"
          aria-label="帮助"
          title="帮助文档见项目 README"
          onClick={() => setNotice('帮助文档见项目 README')}
        >
          <CircleHelp size={19} />
        </button>
        <span className="nv-avatar" aria-label="当前用户 J">
          J
        </span>
      </div>

      {notice && (
        <div className="nv-toast" role="status">
          {notice}
        </div>
      )}
    </header>
  );
}

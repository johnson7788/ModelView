import { lazy, Suspense, useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';

import { AppHeader } from './components/AppHeader';

const ModelLibraryPage = lazy(() =>
  import('./pages/ModelLibraryPage').then((module) => ({ default: module.ModelLibraryPage })),
);
const ModelComparePage = lazy(() =>
  import('./pages/ModelComparePage').then((module) => ({ default: module.ModelComparePage })),
);
const ModelWorkspacePage = lazy(() =>
  import('./pages/ModelWorkspacePage').then((module) => ({ default: module.ModelWorkspacePage })),
);

function ScrollReset() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-frame">
        <ScrollReset />
        <AppHeader />
        <Suspense
          fallback={
            <main className="nv-loader-page">
              <span>正在加载 ModelView 页面…</span>
              <small>MODELVIEW STUDIO / CODE-SPLIT VIEW</small>
            </main>
          }
        >
          <Routes>
            <Route path="/" element={<Navigate to="/library" replace />} />
            <Route path="/library" element={<ModelLibraryPage />} />
            <Route path="/compare" element={<ModelComparePage />} />
            <Route path="/models/:modelId" element={<ModelWorkspacePage />} />
            <Route path="*" element={<Navigate to="/library" replace />} />
          </Routes>
        </Suspense>
      </div>
    </BrowserRouter>
  );
}

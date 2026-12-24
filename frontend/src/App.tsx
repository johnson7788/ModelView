import { useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';

import { AppHeader } from './components/AppHeader';
import { ModelLibraryPage } from './pages/ModelLibraryPage';
import { ModelComparePage } from './pages/ModelComparePage';
import { ModelWorkspacePage } from './pages/ModelWorkspacePage';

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
        <Routes>
          <Route path="/" element={<Navigate to="/library" replace />} />
          <Route path="/library" element={<ModelLibraryPage />} />
          <Route path="/compare" element={<ModelComparePage />} />
          <Route path="/models/:modelId" element={<ModelWorkspacePage />} />
          <Route path="*" element={<Navigate to="/library" replace />} />
        </Routes>
      </div>
    </BrowserRouter>
  );
}

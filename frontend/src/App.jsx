import React from 'react';
import { Routes, Route, useLocation } from 'react-router-dom';
import { AnimatePresence } from 'framer-motion';

import Navbar from './components/Navbar';
import ScreeningWorkspace from './pages/ScreeningWorkspace';
import ModelEvaluation from './pages/ModelEvaluation';

function App() {
  const location = useLocation();

  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1 relative">
        <AnimatePresence mode="wait">
          <Routes location={location} key={location.pathname}>
            <Route path="/" element={<ScreeningWorkspace />} />
            <Route path="/evaluation" element={<ModelEvaluation />} />
          </Routes>
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;

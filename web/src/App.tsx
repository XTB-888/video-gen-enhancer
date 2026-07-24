import { Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import Training from './pages/Training';
import Inference from './pages/Inference';
import Models from './pages/Models';
import Checkpoints from './pages/Checkpoints';
import Evaluation from './pages/Evaluation';
import Settings from './pages/Settings';

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="training" element={<Training />} />
        <Route path="inference" element={<Inference />} />
        <Route path="models" element={<Models />} />
        <Route path="checkpoints" element={<Checkpoints />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="settings" element={<Settings />} />
      </Route>
    </Routes>
  );
}

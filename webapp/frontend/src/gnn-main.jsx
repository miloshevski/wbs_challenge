import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import GnnApp from './gnn/GnnApp.jsx';
import './styles.css';

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <GnnApp />
  </StrictMode>,
);

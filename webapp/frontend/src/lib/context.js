import { createContext, useContext } from 'react';

/**
 * Cross-panel actions (open details, drive the graph, change the selection).
 * The value is created once in App with stable callbacks, so consumers do not re-render on state changes.
 */
export const ExplorerContext = createContext(null);

export function useExplorer() {
  const value = useContext(ExplorerContext);
  if (!value) throw new Error('useExplorer must be used inside ExplorerContext');
  return value;
}

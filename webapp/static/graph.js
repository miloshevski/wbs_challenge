/* Minimal dependency-free SVG force graph with zoom, pan, drag, selection and filtering. */
(function () {
  'use strict';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const STYLE = {
    PharmaceuticalProduct: { shape: 'rect', r: 11, color: 'var(--product)' },
    RegistryIngredient: { shape: 'circle', r: 6, color: 'var(--ingredient)' },
    RegistryIngredientDescription: { shape: 'diamond', r: 7, color: 'var(--description)' },
    DDInterDrug: { shape: 'circle', r: 10, color: 'var(--drug)' },
    DrugInteraction: { shape: 'diamond', r: 10, color: 'var(--interaction)' },
    ClinicalStudy: { shape: 'square', r: 7, color: 'var(--study)' },
    DataSource: { shape: 'hex', r: 12, color: 'var(--source)' },
  };
  const SEVERITY_COLOR = { Major: 'var(--major)', Moderate: 'var(--moderate)', Minor: 'var(--minor)', Unknown: 'var(--unknown)' };
  const LINK_LENGTH = {
    CONTAINS_INGREDIENT: 45, HAS_INGREDIENT_DESCRIPTION: 45, MAPS_TO_DDINTER_DRUG: 50, INVOLVES_DRUG: 70,
    CANDIDATE_EVIDENCE_FOR: 80, MENTIONS_DRUG: 90, FROM_SOURCE: 140,
  };

  function el(name, attrs) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    return node;
  }

  function shapeFor(style) {
    const r = style.r;
    switch (style.shape) {
      case 'rect': return el('rect', { x: -r * 1.3, y: -r * 0.85, width: r * 2.6, height: r * 1.7, rx: 4 });
      case 'square': return el('rect', { x: -r, y: -r, width: 2 * r, height: 2 * r, rx: 2 });
      case 'diamond': return el('polygon', { points: `0,${-r * 1.2} ${r * 1.2},0 0,${r * 1.2} ${-r * 1.2},0` });
      case 'hex': {
        const pts = [];
        for (let i = 0; i < 6; i++) { const a = Math.PI / 3 * i; pts.push(`${(r * Math.cos(a)).toFixed(1)},${(r * Math.sin(a)).toFixed(1)}`); }
        return el('polygon', { points: pts.join(' ') });
      }
      default: return el('circle', { r });
    }
  }

  function truncate(text, max) {
    text = String(text ?? '');
    return text.length > max ? text.slice(0, max - 1) + '…' : text;
  }

  class KGGraph {
    constructor(svg, options) {
      this.svg = svg;
      this.opts = options || {};
      this.nodes = new Map();
      this.edges = new Map();
      this.view = { x: 0, y: 0, k: 1 };
      this.filter = () => true;
      this.selected = null;
      this.alpha = 0;
      this.frame = null;
      this.viewport = el('g', { class: 'viewport' });
      this.edgeLayer = el('g', { class: 'edges' });
      this.nodeLayer = el('g', { class: 'nodes' });
      this.viewport.append(this.edgeLayer, this.nodeLayer);
      svg.append(this.viewport);
      this._bindPointer();
    }

    static styleFor(node) {
      const style = { ...(STYLE[node.type] || { shape: 'circle', r: 7, color: 'var(--muted)' }) };
      if (node.type === 'DrugInteraction') style.color = SEVERITY_COLOR[node.severity] || 'var(--unknown)';
      return style;
    }

    get size() { const box = this.svg.getBoundingClientRect(); return { w: box.width || 600, h: box.height || 400 }; }

    clear() {
      this.nodes.clear(); this.edges.clear();
      this.edgeLayer.replaceChildren(); this.nodeLayer.replaceChildren();
      this.selected = null;
    }

    setData(data, anchors) {
      this.clear();
      const added = this.merge(data, null, anchors);
      this.view = { x: 0, y: 0, k: 1 };
      this._applyView();
      this._run(1, () => this.fit());
      return added;
    }

    /** Merge nodes/edges; new nodes start near `originId`. Returns ids of newly added nodes. */
    merge(data, originId, anchors) {
      const origin = originId && this.nodes.get(originId);
      const { w, h } = this.size;
      const added = [];
      for (const raw of data.nodes || []) {
        const existing = this.nodes.get(raw.id);
        if (existing) { Object.assign(existing.data, raw); if (anchors && anchors.has(raw.id)) existing.anchor = true; continue; }
        const angle = Math.random() * Math.PI * 2, dist = origin ? 30 + Math.random() * 40 : Math.random() * 120;
        const node = {
          id: raw.id, data: raw, anchor: !!(anchors && anchors.has(raw.id)), addedBy: originId || null,
          x: (origin ? origin.x : (w / 2 - this.view.x) / this.view.k) + Math.cos(angle) * dist,
          y: (origin ? origin.y : (h / 2 - this.view.y) / this.view.k) + Math.sin(angle) * dist,
          vx: 0, vy: 0, fixed: false, degree: 0,
        };
        this.nodes.set(raw.id, node);
        this._createNode(node);
        added.push(raw.id);
      }
      for (const raw of data.edges || []) {
        if (this.edges.has(raw.id) || !this.nodes.has(raw.source) || !this.nodes.has(raw.target)) continue;
        const edge = { id: raw.id, data: raw, source: this.nodes.get(raw.source), target: this.nodes.get(raw.target) };
        edge.el = el('line', { class: `g-edge ${raw.type}` });
        const title = el('title'); title.textContent = raw.type.replaceAll('_', ' ').toLowerCase();
        edge.el.append(title);
        this.edges.set(raw.id, edge);
        this.edgeLayer.append(edge.el);
      }
      this._recountDegrees();
      this.applyFilter();
      if (originId) this._run(0.6);
      return added;
    }

    remove(ids) {
      for (const id of ids) {
        const node = this.nodes.get(id);
        if (!node || node.anchor) continue;
        node.el.remove();
        this.nodes.delete(id);
      }
      for (const [id, edge] of this.edges) {
        if (!this.nodes.has(edge.source.id) || !this.nodes.has(edge.target.id)) { edge.el.remove(); this.edges.delete(id); }
      }
      if (this.selected && !this.nodes.has(this.selected)) this.selected = null;
      this._recountDegrees();
      this.applyFilter();
      this._run(0.3);
    }

    /** Remove nodes added by expanding `originId` (recursively) that no other kept node still needs. */
    collapse(originId) {
      const drop = new Set();
      let frontier = [originId];
      while (frontier.length) {
        const next = [];
        for (const node of this.nodes.values()) {
          if (frontier.includes(node.addedBy) && !node.anchor && node.id !== originId && !drop.has(node.id)) {
            drop.add(node.id); next.push(node.id);
          }
        }
        frontier = next;
      }
      this.remove(drop);
      return drop.size;
    }

    neighbors(id) {
      const out = new Set();
      for (const edge of this.edges.values()) {
        if (edge.source.id === id) out.add(edge.target.id);
        if (edge.target.id === id) out.add(edge.source.id);
      }
      return out;
    }

    setFilter(fn) { this.filter = fn; this.applyFilter(); }

    applyFilter() {
      let visible = 0;
      for (const node of this.nodes.values()) {
        node.visible = node.anchor || node.id === this.selected || this.filter(node.data);
        node.el.style.display = node.visible ? '' : 'none';
        if (node.visible) visible++;
      }
      for (const edge of this.edges.values()) {
        edge.el.style.display = edge.source.visible && edge.target.visible ? '' : 'none';
      }
      this._updateLabels();
      this._highlight();
      if (this.opts.onStats) this.opts.onStats({ nodes: this.nodes.size, edges: this.edges.size, visible });
    }

    select(id, silent) {
      this.selected = this.nodes.has(id) ? id : null;
      for (const node of this.nodes.values()) node.el.classList.toggle('selected', node.id === this.selected);
      this.applyFilter();
      if (!silent && this.selected && this.opts.onSelect) this.opts.onSelect(this.nodes.get(id).data);
    }

    focus(id) {
      const node = this.nodes.get(id);
      if (!node) return;
      const { w, h } = this.size;
      this.view.x = w / 2 - node.x * this.view.k;
      this.view.y = h / 2 - node.y * this.view.k;
      this._applyView();
    }

    zoomBy(factor, cx, cy) {
      const { w, h } = this.size;
      cx = cx ?? w / 2; cy = cy ?? h / 2;
      const k = Math.min(4, Math.max(0.15, this.view.k * factor));
      this.view.x = cx - (cx - this.view.x) * (k / this.view.k);
      this.view.y = cy - (cy - this.view.y) * (k / this.view.k);
      this.view.k = k;
      this._applyView();
    }

    fit() {
      const shown = [...this.nodes.values()].filter((n) => n.visible);
      if (!shown.length) return;
      const xs = shown.map((n) => n.x), ys = shown.map((n) => n.y);
      const minX = Math.min(...xs) - 40, maxX = Math.max(...xs) + 40, minY = Math.min(...ys) - 30, maxY = Math.max(...ys) + 30;
      const { w, h } = this.size;
      const k = Math.min(2, Math.max(0.15, Math.min(w / (maxX - minX), h / (maxY - minY))));
      this.view = { k, x: w / 2 - ((minX + maxX) / 2) * k, y: h / 2 - ((minY + maxY) / 2) * k };
      this._applyView();
    }

    // ----- internals -----------------------------------------------------------
    _createNode(node) {
      const style = KGGraph.styleFor(node.data);
      const g = el('g', { class: `g-node t-${node.data.type}`, tabindex: '0', role: 'button' });
      const shape = shapeFor(style);
      shape.setAttribute('class', 'shape');
      shape.setAttribute('fill', style.color);
      g.append(shape);
      if (node.data.type === 'ClinicalStudy' || (node.data.type === 'DrugInteraction' && node.data.study_candidate_count > 0)) {
        g.append(el('circle', { class: 'pending-ring', r: style.r + 5 }));
      }
      const label = el('text', { x: style.r + 6, y: 4 });
      label.textContent = truncate(node.data.label, 30);
      g.append(label);
      const title = el('title');
      title.textContent = `${node.data.label} (${node.data.type})${node.data.severity ? ' · source severity ' + node.data.severity : ''}`;
      g.append(title);
      g.setAttribute('aria-label', title.textContent);
      g.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          if (event.shiftKey && this.opts.onExpand) this.opts.onExpand(node.data);
          else this.select(node.id);
        }
      });
      node.el = g; node.label = label;
      this.nodeLayer.append(g);
    }

    _recountDegrees() {
      for (const node of this.nodes.values()) node.degree = 0;
      for (const edge of this.edges.values()) { edge.source.degree++; edge.target.degree++; }
    }

    _updateLabels() {
      const many = [...this.nodes.values()].filter((n) => n.visible).length > 90;
      const near = this.selected ? this.neighbors(this.selected) : new Set();
      for (const node of this.nodes.values()) {
        const type = node.data.type;
        const important = node.anchor || node.id === this.selected || near.has(node.id) ||
          type === 'PharmaceuticalProduct' || (!many && type !== 'RegistryIngredient');
        node.label.style.display = important || !many ? '' : 'none';
        node.el.classList.toggle('anchor', node.anchor);
      }
    }

    _highlight() {
      const near = this.selected ? this.neighbors(this.selected) : null;
      for (const node of this.nodes.values()) {
        node.el.classList.toggle('dim', !!near && node.id !== this.selected && !near.has(node.id));
      }
      for (const edge of this.edges.values()) {
        edge.el.classList.toggle('hl', !!this.selected && (edge.source.id === this.selected || edge.target.id === this.selected));
      }
    }

    _applyView() {
      this.viewport.setAttribute('transform', `translate(${this.view.x.toFixed(1)},${this.view.y.toFixed(1)}) scale(${this.view.k.toFixed(3)})`);
    }

    _run(alpha, done) {
      this.alpha = Math.max(this.alpha, alpha);
      this._done = done || this._done;
      if (this.frame) return;
      const step = () => {
        for (let i = 0; i < 3 && this.alpha > 0.01; i++) this._tick();
        this._render();
        if (this.alpha > 0.01) { this.frame = requestAnimationFrame(step); }
        else { this.frame = null; const cb = this._done; this._done = null; if (cb) cb(); }
      };
      this.frame = requestAnimationFrame(step);
    }

    _tick() {
      const nodes = [...this.nodes.values()];
      const alpha = this.alpha;
      // pairwise repulsion (graphs are kept small by capped neighbourhood loading)
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          let dx = b.x - a.x, dy = b.y - a.y;
          let d2 = dx * dx + dy * dy;
          if (d2 > 160000) continue;
          if (d2 < 1) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d2 = 1; }
          const force = (900 * alpha) / d2;
          a.vx -= dx * force; a.vy -= dy * force; b.vx += dx * force; b.vy += dy * force;
        }
      }
      for (const edge of this.edges.values()) {
        const a = edge.source, b = edge.target;
        const dx = b.x - a.x, dy = b.y - a.y;
        const d = Math.sqrt(dx * dx + dy * dy) || 1;
        const target = LINK_LENGTH[edge.data.type] || 70;
        const strength = 0.08 / Math.max(1, Math.min(a.degree, b.degree) * 0.5);
        const k = ((d - target) / d) * alpha * strength * 10;
        a.vx += dx * k; a.vy += dy * k; b.vx -= dx * k; b.vy -= dy * k;
      }
      let cx = 0, cy = 0;
      for (const n of nodes) { cx += n.x; cy += n.y; }
      cx /= nodes.length || 1; cy /= nodes.length || 1;
      const { w, h } = this.size;
      const gx = (w / 2 - this.view.x) / this.view.k, gy = (h / 2 - this.view.y) / this.view.k;
      for (const n of nodes) {
        if (n.fixed) { n.vx = n.vy = 0; continue; }
        n.vx += (gx - cx) * 0.002 * alpha + (cx - n.x) * 0.012 * alpha;
        n.vy += (gy - cy) * 0.002 * alpha + (cy - n.y) * 0.012 * alpha;
        n.vx *= 0.6; n.vy *= 0.6;
        n.x += Math.max(-30, Math.min(30, n.vx));
        n.y += Math.max(-30, Math.min(30, n.vy));
      }
      this.alpha *= 0.975;
    }

    _render() {
      for (const node of this.nodes.values()) node.el.setAttribute('transform', `translate(${node.x.toFixed(1)},${node.y.toFixed(1)})`);
      for (const edge of this.edges.values()) {
        edge.el.setAttribute('x1', edge.source.x.toFixed(1)); edge.el.setAttribute('y1', edge.source.y.toFixed(1));
        edge.el.setAttribute('x2', edge.target.x.toFixed(1)); edge.el.setAttribute('y2', edge.target.y.toFixed(1));
      }
    }

    _bindPointer() {
      const svg = this.svg;
      let drag = null;
      let lastClick = null;
      const point = (event) => { const box = svg.getBoundingClientRect(); return { x: event.clientX - box.left, y: event.clientY - box.top }; };
      const nodeFromEvent = (event) => {
        const g = event.target.closest && event.target.closest('.g-node');
        if (!g) return null;
        for (const node of this.nodes.values()) if (node.el === g) return node;
        return null;
      };
      svg.addEventListener('pointerdown', (event) => {
        if (event.button !== 0) return;
        const p = point(event);
        const node = nodeFromEvent(event);
        drag = { node, start: p, last: p, moved: false };
        svg.setPointerCapture(event.pointerId);
        if (!node) svg.classList.add('panning');
      });
      svg.addEventListener('pointermove', (event) => {
        if (!drag) return;
        const p = point(event);
        if (Math.hypot(p.x - drag.start.x, p.y - drag.start.y) > 4) drag.moved = true;
        if (!drag.moved) return;
        if (drag.node) {
          drag.node.fixed = true;
          drag.node.x = (p.x - this.view.x) / this.view.k;
          drag.node.y = (p.y - this.view.y) / this.view.k;
          this._run(0.15);
          this._render();
        } else {
          this.view.x += p.x - drag.last.x; this.view.y += p.y - drag.last.y;
          this._applyView();
        }
        drag.last = p;
      });
      const end = (event) => {
        if (!drag) return;
        svg.classList.remove('panning');
        if (!drag.moved && event.type === 'pointerup') {
          if (drag.node) {
            const now = performance.now();
            const isDouble = lastClick && lastClick.id === drag.node.id && now - lastClick.t < 400;
            lastClick = isDouble ? null : { id: drag.node.id, t: now };
            if (isDouble && this.opts.onExpand) this.opts.onExpand(drag.node.data);
            else this.select(drag.node.id);
          } else { this.select(null, true); }
        }
        drag = null;
      };
      svg.addEventListener('pointerup', end);
      svg.addEventListener('pointercancel', end);
      svg.addEventListener('dblclick', (event) => event.preventDefault());
      svg.addEventListener('wheel', (event) => {
        event.preventDefault();
        const p = point(event);
        this.zoomBy(Math.exp(-event.deltaY * 0.0015), p.x, p.y);
      }, { passive: false });
    }
  }

  KGGraph.STYLE = STYLE;
  KGGraph.SEVERITY_COLOR = SEVERITY_COLOR;
  window.KGGraph = KGGraph;
})();

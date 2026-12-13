import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizeSearch, medicineSearchIndex, matchesSearch, zoomViewport} from '../webapp/gnn_static/ui-utils.mjs';

test('Cyrillic, Latin, case and punctuation share searchable forms', () => {
  assert.equal(normalizeSearch('ИБУПРОФЕН'), 'ibuprofen');
  assert.equal(normalizeSearch('ѓ ќ љ њ џ ж ч ш ѕ'), 'gj kj lj nj dzh zh ch sh dz');
  const index = medicineSearchIndex({name:'TYLOL HOT', cyrillic:'ТИЛОЛ ХОТ',
    ingredient:'paracetamol, chlorpheniramine, pseudoephedrine', brand_id:'MKROW005059'});
  for (const query of ['TYLOL HOT', 'тилол хот', 'TiLoL  HOT', 'ПАРАЦЕТАМОЛ', 'hot paracetamol', 'MKROW005059']) {
    assert.ok(matchesSearch(index, query), query);
  }
  assert.equal(matchesSearch(index, 'ibuprofen'), false);
  assert.equal(matchesSearch(index, 'hot nonexistent'), false);
});
test('zoom keeps its anchor fixed and bounds repeated zooming', () => {
  const view = {x:0,y:0,width:1000,height:500};
  assert.deepEqual(zoomViewport(view, 2), {x:250,y:125,width:500,height:250});
  assert.deepEqual(zoomViewport(view, 2, {x:0,y:0}), {x:0,y:0,width:500,height:250});
  assert.equal(zoomViewport(view, 100).width, 220);
  assert.equal(zoomViewport(view, .01).width, 2200);
});

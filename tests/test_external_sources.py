import tempfile
import unittest
from pathlib import Path

from scripts.download_mk_registry import parse_detail, parse_rows
from scripts.prepare_external_sources import parse_fda, resolve_name, split_drugs

FDA_PAGE = '''<h3>Table 3-2: Examples of clinical index inhibitors for P450-mediated metabolisms</h3>
<table><tr><th>Enzyme</th><th>Strong index inhibitors</th><th>Moderate index inhibitors</th></tr>
<tr><td>CYP3A</td><td>clarithromycin (a), itraconazole (a,b), ketoconazole</td><td>fluconazole, -</td></tr></table>
<h3>Table 5-1: Examples of in vitro transporter substrates</h3>
<table><tr><th>Transporter</th><th>Gene</th><th>Substrate</th></tr>
<tr><td>P-gp</td><td>ABCB1</td><td>digoxin, fexofenadine (a,b,c,d)</td></tr></table>'''


class FdaParserTests(unittest.TestCase):
    def test_split_drugs_removes_footnotes_and_placeholders(self):
        self.assertEqual(split_drugs('clarithromycin (a), itraconazole (a,b) , -'), ['clarithromycin', 'itraconazole'])
        self.assertEqual(split_drugs('elacridar (GF120918) (a)'), ['elacridar (GF120918)'])

    def test_parse_tables_roles_strength_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'page.html'
            path.write_text(FDA_PAGE, encoding='utf-8')
            rows = parse_fda(path, 'page.html')
        inhibitors = {(r['drug_name'], r['strength']) for r in rows if r['role'] == 'inhibitor'}
        self.assertEqual(inhibitors, {('clarithromycin', 'strong'), ('itraconazole', 'strong'), ('ketoconazole', 'strong'),
                                      ('fluconazole', 'moderate')})
        digoxin = next(r for r in rows if r['drug_name'] == 'digoxin')
        self.assertEqual((digoxin['target'], digoxin['gene'], digoxin['role'], digoxin['context']),
                         ('P-gp', 'ABCB1', 'substrate', 'in_vitro'))
        self.assertTrue(all(r['context'] == 'clinical' for r in rows if r['role'] == 'inhibitor'))


class IdentityTests(unittest.TestCase):
    def test_resolve_name_rules(self):
        by_name = {'digoxin': {'D1'}, 'twin': {'D2', 'D3'}}
        by_rxcui = {'9384': {'D9'}}
        rxnav = {'rifampin': ['9384'], 'multi': ['1', '2']}
        unspecified = {'D1', 'D9'}
        self.assertEqual(resolve_name('Digoxin', by_name, by_rxcui, rxnav, unspecified), ('D1', 'ddinter_exact_name'))
        self.assertEqual(resolve_name('rifampin', by_name, by_rxcui, rxnav, unspecified),
                         ('D9', 'rxnav_exact_name_to_onsides_mapping'))
        self.assertEqual(resolve_name('twin', by_name, by_rxcui, rxnav, unspecified), ('', 'ambiguous'))
        self.assertEqual(resolve_name('multi', by_name, by_rxcui, rxnav, unspecified), ('', 'unmatched'))
        onsides_names = {'rifampin us': ['9384'], 'two ids': ['1', '9384']}
        self.assertEqual(resolve_name('Rifampin US', by_name, by_rxcui, {}, unspecified, onsides_names),
                         ('D9', 'rxnorm_ingredient_name_to_onsides_mapping'))
        self.assertEqual(resolve_name('two ids', by_name, by_rxcui, {}, unspecified, onsides_names), ('', 'unmatched'))


class RegistryParserTests(unittest.TestCase):
    def test_list_rows_and_detail_fields(self):
        page = '''<table><tbody><tr><td class="latinName">ABAKTAL</td><td class="strength">400 mg</td>
            <td class="options"><a href="/drugsregister:detaileddrug/50858?t:ac=overview">x</a></td></tr></tbody></table>'''
        rows = parse_rows(page)
        self.assertEqual(rows, [{'latinName': 'ABAKTAL', 'strength': '400 mg', 'options': 'x', 'registry_id': '50858'}])
        detail = '''<div>Име на лекот (кирилица): АБАКТАЛ Име на лекот (латиница): ABAKTAL EAN код: 3838957037360 Генеричко</div>
            <a href="/drugsregister.detaileddrugsregistercomponent:downloadguide/50858?t:ac=detailview/50858">g</a>'''
        record = parse_detail(detail, '50858')
        self.assertEqual((record['ean'], record['latin_name'], record['cyrillic_name']), ('3838957037360', 'ABAKTAL', 'АБАКТАЛ'))
        self.assertTrue(record['guide_url'].endswith('downloadguide/50858?t:ac=detailview/50858'))
        self.assertEqual(record['report_url'], '')


if __name__ == '__main__':
    unittest.main()

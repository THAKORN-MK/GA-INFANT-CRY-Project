import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from protocol import C, audit, plan, role

class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = audit()
    def test_plan_size(self):
        self.assertEqual(len(plan(self.rows)),1045*5)
    def test_hidden_and_groups(self):
        for h in C["labels"]:
            by_role = {}
            for r in self.rows:
                k = role(r,h)
                self.assertEqual(k=="unknown_eval", r["label"]==h)
                by_role.setdefault(k,set()).add(r["group_id"])
            self.assertEqual(len(by_role),4)
            self.assertEqual(sum(map(len,by_role.values())),len(set.union(*by_role.values())))
    def test_inner_folds_cover_four_known_classes(self):
        for h in C["labels"]:
            for fold in C["inner_folds"]:
                labels = {r["label"] for r in self.rows if role(r,h)=="search_train" and int(r["validation_fold"])==fold}
                self.assertEqual(labels,set(C["labels"])-{h})

if __name__=="__main__": unittest.main()

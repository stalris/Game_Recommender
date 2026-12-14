import unittest
import numpy as np
import pandas as pd
from experiments.recommendation.catalog_tag_discovery import evaluate, summary, visual_scores, tokens


class TagDiscoveryTests(unittest.TestCase):
    def test_mean_cosine(self):
        frames = np.array([[1., 0.], [0., 1.]])
        text = np.array([[1., 0.], [1., 0.]])
        np.testing.assert_allclose(visual_scores(frames.mean(0)[None, :], text.mean(0)[None, :]), [[.5]])

    def test_recovery_and_unknown(self):
        c = pd.DataFrame({'steam_app_id':['1','2','3'], 'tags':['FPS,Shooter','Shooter,Action','Action']})
        p = pd.DataFrame({'game_id':['a','b'], 'steam_app_id':['1','']})
        vocab = ['Action','FPS','Shooter']
        r = evaluate(c, p, vocab, np.array([[0.,.9,.8],[0.,0.,0.]]))
        self.assertEqual(len(r), 6)
        self.assertEqual(set(r.game_id), {'a'})
        self.assertEqual(set(r.tag), {'FPS','Shooter'})
        self.assertTrue((r[r.method=='clip']['rank']==1).all())
        self.assertEqual(summary(r).query("method=='clip' and scope=='all'").iloc[0].hit_at_5, 1)
        self.assertEqual(tokens('FPS, FPS, Shooter'), {'FPS','Shooter'})

    def test_ties(self):
        c = pd.DataFrame({'steam_app_id':['1','2'], 'tags':['FPS','Action']})
        p = pd.DataFrame({'game_id':['a'], 'steam_app_id':['1']})
        r = evaluate(c, p, ['Action','FPS'], np.zeros((1,2)))
        self.assertEqual(r[r.method=='clip'].iloc[0]['rank'], 1.5)


if __name__ == '__main__':
    unittest.main()

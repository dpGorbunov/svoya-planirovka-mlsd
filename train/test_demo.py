"""Проверка сборки и правок на стенде Gradio."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("plan3d_pipeline"), "Нужен стенд сборки квартир")
class OpeningTest(unittest.TestCase):
    def test_external_openings_clear_through_wall(self):
        from demo_agent import build_flat
        from plan3d_pipeline.blender.template_scene import compile_geometry

        # Комната 4 x 4 м, окно уже наружной стены, вход напротив.
        prediction = {
            "width": 600,
            "height": 600,
            "m_per_px": 0.01,
            "refused": False,
            "rooms": [{"kind": "r", "polygon": [[100, 100], [500, 100], [500, 500], [100, 500]], "number_read": 16}],
            "windows": [{"rect": [200, 85, 350, 100]}],
            "doors": [{"rect": [200, 500, 290, 525], "leaf": True, "swing": "u", "hinge": [200, 500]}],
        }
        flat, _, _ = build_flat(prediction, False)
        data = compile_geometry(flat)
        self.assertCountEqual([o["kind"] for o in data["openings"]], ["window", "door"])

        # Луч на высоте 1,4 м проходит сквозь окно и дверь, но не через простенок.
        def blocked(x):
            return any(x0 < x < x1 and z0 < 1.4 < z1 for x0, _, z0, x1, _, z1 in (w["box"] for w in data["walls"]))

        self.assertFalse(blocked(2.45))
        self.assertTrue(blocked(3.9))


@unittest.skipUnless(find_spec("plan3d_pipeline"), "Нужен стенд сборки квартир")
class EditTest(unittest.TestCase):
    def test_empty_edit_keeps_apartment(self):
        from demo import build_ui

        page = build_ui(agent=True, gateway=True)
        edit = next(event.fn for event in page.fns.values() if event.name == "apply_edit")
        for prompt in ("", "   "):
            response = edit(prompt, object())
            self.assertEqual(len(response), 1)
            output, update = next(iter(response.items()))
            self.assertFalse(output.interactive)
            self.assertTrue(update["visible"])
            self.assertIn("Введите", update["value"])

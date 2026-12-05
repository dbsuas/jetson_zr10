"""Offline tests: python3 -m unittest -v test_suas.py (no ZR10 required)."""

import json
from pathlib import Path
import struct
import tempfile
import time
import unittest

import numpy as np
import suas_settings as c
from suas_zr10 import (Detection, TargetLock, PitchFilter, ZR10, ColorHistory,
                       classify_color, article_pixels, measure_colors,
                       nearest_suitcase, normalize_pwm, auto_axis_command,
                       auto_zoom_direction, make_report, save_report,
                       validate_settings, siyi_packet)


class ConfigAndProtocolTests(unittest.TestCase):
    def test_config_valid(self):
        validate_settings()

    def test_siyi_crc_and_packet_header(self):
        data = siyi_packet(0x07, struct.pack('<bb', 9, -5), 12)
        self.assertEqual(data[:3], b'\x55\x66\x01')
        self.assertEqual(data[7], 0x07)
        self.assertEqual(len(data), 12)

    def test_pitch_yaw_command_and_inversion(self):
        cam = ZR10('unused', dry_run=True)
        try:
            cam.move(9, -5, .2)
            command, payload = cam.sent_packets[-1]
            self.assertEqual(command, 0x07)
            signs = (-1 if c.INVERT_YAW else 1, -1 if c.INVERT_PITCH else 1)
            self.assertEqual(struct.unpack('<bb', payload), (9*signs[0], -5*signs[1]))
            cam.stop_axes()
            self.assertEqual(cam.sent_packets[-1], (0x07, b'\x00\x00'))
            cam.set_zoom(1, .2)
            self.assertEqual(cam.sent_packets[-1], (0x05, b'\x01'))
            cam.stop_zoom()
            self.assertEqual(cam.sent_packets[-1], (0x05, b'\x00'))
        finally:
            cam.close()


class TargetSafetyTests(unittest.TestCase):
    def setUp(self):
        self.p1 = Detection(20, 20, 60, 160, 0, 'person', .90, 7)
        self.p2 = Detection(20, 20, 60, 160, 0, 'person', .99, 8)
        self.target = TargetLock()

    def test_click_same_id_qualification_and_no_switch(self):
        self.assertTrue(self.target.select(self.p1, 100.0))
        self.assertIsNone(self.target.update([self.p1], 100.5))
        self.assertIsNone(self.target.update([self.p2], 101.0))
        self.assertEqual(self.target.target_id, 7)
        self.assertIsNone(self.target.update([self.p1], 101.4))  # interrupted qualification
        self.assertEqual(self.target.update([self.p1], 104.5), self.p1)
        self.assertTrue(self.target.qualified)
        self.assertIsNone(self.target.update([self.p2], 104.6))
        self.assertEqual(self.target.target_id, 7)

    def test_timeout_must_reselect_even_same_id(self):
        self.target.select(self.p1, 100.0)
        self.target.update([self.p1], 104)
        self.target.update([], 105)
        self.target.mark_missing(105 + c.GRACE_SECONDS + c.RECOVERY_SECONDS + 0.1)
        self.assertTrue(self.target.expired)
        self.assertIsNone(self.target.update([self.p1], 200))

    def test_refuses_suitcase_lock(self):
        case = Detection(0, 0, 20, 20, 28, 'suitcase', 0.9, 55)
        self.assertFalse(self.target.select(case, 0))

    def test_pitch_yaw_screen_error_and_zoom(self):
        target = Detection(670, 210, 770, 350, 0, 'person', .90, 7)
        yaw, pitch, dx, dy = auto_axis_command(target, 960, 540, PitchFilter(), 10)
        self.assertGreater(yaw, 0)
        self.assertEqual(pitch, 0)
        self.assertEqual(auto_zoom_direction(target, 960, 540, dx, dy), 0)
        centered = Detection(455, 200, 505, 310, 0, 'person', .9, 7)
        self.assertEqual(auto_zoom_direction(centered, 960, 540, 0, 0), 1)
        too_large = Detection(50, 10, 910, 530, 0, 'person', .9, 7)
        self.assertEqual(auto_zoom_direction(too_large, 960, 540, 0.3, 0.3), -1)


class ColorTests(unittest.TestCase):
    def setUp(self):
        # 240x160 synthetic mannequin: bright RED shirt, BLUE trousers.
        self.frame = np.zeros((240, 160, 3), dtype=np.uint8)
        self.frame[:] = (22, 22, 22)
        self.frame[47:127, 45:115] = (0, 0, 255)
        self.frame[130:224, 45:115] = (255, 0, 0)
        self.person = Detection(25, 0, 135, 240, 0, 'person', .99, 7,
                                np.asarray([[45, 0], [115, 0], [115, 239], [45, 239]]))

    def test_red_blue_and_neutral_pixels(self):
        for rgb_bgr, expected in [((0, 0, 255), 'red'), ((255, 0, 0), 'blue'),
                                  ((0, 255, 0), 'green'), ((0, 0, 0), 'black'),
                                  ((255, 255, 255), 'white')]:
            pixels = np.tile(np.asarray(rgb_bgr, dtype=np.uint8), (400, 1))
            name, share = classify_color(pixels)
            self.assertEqual(name, expected)
            self.assertGreater(share, .90)

    def test_mask_does_not_mutate_between_regions(self):
        original_polygon = self.person.polygon.copy()
        shirt, _ = article_pixels(self.frame, self.person, c.SHIRT_REGION)
        pants, _ = article_pixels(self.frame, self.person, c.PANTS_REGION)
        self.assertTrue(np.array_equal(self.person.polygon, original_polygon))
        self.assertGreater(len(shirt), 100)
        self.assertGreater(len(pants), 100)

    def test_sample_shirt_pants_and_suitcase(self):
        # Real garment parsing supplies article masks. It must not silently
        # fall back to guessed body rectangles when the model is enabled.
        from garment_parser import GarmentMask
        suitcase = Detection(118, 130, 158, 204, 28, 'suitcase', .96, 33,
                             np.asarray([[118, 130], [158, 130], [158, 204], [118, 204]]))
        self.frame[130:204, 118:158] = (0, 255, 0)
        shirt = GarmentMask(50, 50, 110, 124,
                            np.asarray([[50,50],[110,50],[110,124],[50,124]]),
                            .99, 'Upper-clothes', np.ones((74, 60), dtype=np.uint8))
        pants = GarmentMask(50, 132, 110, 220,
                            np.asarray([[50,132],[110,132],[110,220],[50,220]]),
                            .99, 'Pants', np.ones((88, 60), dtype=np.uint8))
        self.assertNotIn('shirt', measure_colors(self.frame, self.person, suitcase))
        sampled = measure_colors(self.frame, self.person, suitcase,
                                 garment_masks={'shirt':shirt, 'pants':pants})
        self.assertEqual(sampled['shirt']['color'], 'red')
        self.assertEqual(sampled['pants']['color'], 'blue')
        self.assertEqual(sampled['suitcase']['color'], 'green')
        self.assertIs(nearest_suitcase(self.person, [suitcase]), suitcase)

    def test_ambiguous_suitcase_is_not_guessed(self):
        a = Detection(118, 130, 158, 204, 28, 'suitcase', .93)
        b = Detection(118, 130, 158, 204, 28, 'suitcase', .94)
        self.assertIsNone(nearest_suitcase(self.person, [a, b]))

    def test_color_history_and_json_roundtrip(self):
        hist = ColorHistory()
        for _ in range(c.COLOR_MIN_OBSERVATIONS):
            hist.add({'shirt': {'color': 'red', 'fraction': .95,
                                'method': 'test', 'pixels': 200}})
        self.assertEqual(hist.summary()['shirt']['color'], 'red')
        self.assertEqual(hist.summary()['pants']['color'], 'unknown')
        target = TargetLock()
        target.select(self.person, 1.0)
        report = make_report(target, hist, self.person)
        self.assertIsNone(report['identification']['latitude'])
        with tempfile.TemporaryDirectory() as folder:
            saved = save_report(report, folder)
            with saved.open() as fh:
                decoded = json.load(fh)
            self.assertEqual(decoded['identification']['shirt_color'], 'red')
            self.assertEqual(decoded['status'], 'requires_human_review')



class DirectRGBTests(unittest.TestCase):
    """Regression tests for direct 0-255 RGB analysis (no HSV)."""

    def test_raw_rgb_preserved_not_bgr(self):
        from suas_zr10 import analyze_rgb_pixels
        bgr = np.tile(np.asarray((10, 70, 210), dtype=np.uint8), (400, 1))
        result = analyze_rgb_pixels(bgr)
        self.assertEqual(result['dominant_rgb'], [210, 70, 10])
        self.assertEqual(result['median_rgb'], [210, 70, 10])
        self.assertEqual(result['pixels'], 400)
        self.assertEqual(sum(result['pixel_counts'].values()), 400)

    def test_shades_neutrals_and_rgb_classes(self):
        from suas_zr10 import analyze_rgb_pixels
        samples = {
            'red': (220, 30, 40), 'blue': (40, 80, 210),
            'light blue': (120, 160, 220), 'navy': (30, 50, 100),
            'green': (35, 90, 45), 'white': (238, 236, 232),
            'gray': (125, 128, 130), 'black': (20, 20, 20),
            'tan': (190, 160, 120), 'brown': (114, 70, 35),
            'yellow': (248, 225, 30), 'orange': (235, 128, 26),
            'pink': (244, 150, 180), 'purple': (130, 60, 160),
        }
        for name, rgb in samples.items():
            expected = 'blue' if name in ('navy', 'light blue') else name
            with self.subTest(name=name):
                pixels = np.tile(np.array(rgb[::-1], dtype=np.uint8), (300, 1))
                self.assertEqual(analyze_rgb_pixels(pixels)['color'], expected)

    def test_mixed_pixels_refuse_color_if_no_dominance(self):
        from suas_zr10 import analyze_rgb_pixels
        red = np.tile(np.array([0, 0, 255], dtype=np.uint8), (100, 1))
        blue = np.tile(np.array([255, 0, 0], dtype=np.uint8), (100, 1))
        green = np.tile(np.array([0, 255, 0], dtype=np.uint8), (100, 1))
        result = analyze_rgb_pixels(np.concatenate([red, blue, green]))
        self.assertEqual(result['color'], 'unknown')
        self.assertEqual(result['pixel_counts']['red'], 100)
        self.assertEqual(result['pixel_counts']['blue'], 100)
        self.assertEqual(result['pixel_counts']['green'], 100)

    def test_clicked_point_patch_and_rgb_csv_export(self):
        from suas_zr10 import (point_patch_region, normalized_box_point,
                               export_article_rgb_csv, analyze_rgb_pixels)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        frame[:] = (180, 90, 20)  # blueish BGR background
        frame[40:80, 40:80] = (7, 21, 231)  # red RGB(231,21,7) garment
        d = Detection(20, 20, 100, 100, 0, 'person', .95, 12)
        self.assertIsNone(normalized_box_point(d, 0, 0))
        point = normalized_box_point(d, 60, 60)
        self.assertEqual(point, (0.5, 0.5))
        region = point_patch_region(point)
        pixels, _ = article_pixels(frame, d, region)
        self.assertEqual(analyze_rgb_pixels(pixels)['dominant_rgb'], [231, 21, 7])
        with tempfile.TemporaryDirectory() as root:
            outfile = Path(root) / 'pixels.csv'
            count, _ = export_article_rgb_csv(frame, d, region, outfile)
            self.assertEqual(count, len(pixels))
            rows = outfile.read_text().splitlines()
            self.assertEqual(rows[0], 'R,G,B')
            self.assertEqual(rows[1], '231,21,7')
            self.assertEqual(len(rows), count + 1)

    def test_clicked_sample_can_override_contaminated_auto_roi(self):
        from suas_zr10 import measure_colors
        frame = np.zeros((240, 160, 3), dtype=np.uint8)
        frame[:] = (255, 0, 0)  # background/object blue
        frame[60:95, 65:95] = (0, 0, 255)  # small red shirt patch
        person = Detection(20, 5, 140, 235, 0, 'person', .95, 7)
        automatic = measure_colors(frame, person, None)
        chosen = measure_colors(frame, person, None,
                                sample_points={'shirt': ((80 - 20)/120, (75 - 5)/230)})
        # No person segmentation mask -> automatic ROI is unsafe and omitted.
        # A deliberate clicked point is still allowed for bench diagnostics.
        self.assertNotIn('shirt', automatic)
        self.assertEqual(chosen['shirt']['color'], 'red')
        self.assertIn('clicked_patch', chosen['shirt']['method'])

    def test_report_carries_measured_rgb_triple(self):
        from suas_zr10 import analyze_rgb_pixels
        measurements = analyze_rgb_pixels(
            np.tile(np.array([11, 55, 217], dtype=np.uint8), (500, 1)))
        measurements['method'] = 'test_rgb'
        history = ColorHistory()
        for _ in range(c.COLOR_MIN_OBSERVATIONS):
            history.add({'shirt': measurements})
        target = TargetLock()
        person = Detection(0, 0, 100, 200, 0, 'person', .98, 7)
        target.select(person, 1)
        report = make_report(target, history, person)
        self.assertEqual(report['identification']['shirt_rgb'], [217, 55, 11])
        self.assertEqual(report['identification']['color_details']['shirt']['pixel_counts']['red'], 500)

class WheelTests(unittest.TestCase):
    def test_neutral_movement_and_reverse(self):
        self.assertEqual(normalize_pwm(c.MK32_PWM_CENTER), 0)
        self.assertEqual(normalize_pwm(65535), 0)
        self.assertAlmostEqual(normalize_pwm(c.MK32_PWM_HIGH), 1.0)
        self.assertAlmostEqual(normalize_pwm(c.MK32_PWM_LOW), -1.0)
        self.assertAlmostEqual(normalize_pwm(c.MK32_PWM_HIGH, reverse=True), -1.0)
        self.assertEqual(normalize_pwm(c.MK32_PWM_CENTER + 20), 0)

    def test_wheel_channels_as_requested(self):
        self.assertEqual(c.MK32_YAW_CHANNEL, 12)
        self.assertEqual(c.MK32_PITCH_CHANNEL, 13)
        self.assertEqual(c.MK32_ZOOM_CHANNEL, 14)
        self.assertFalse(c.MK32_ENABLED)



class MannequinDetectionTests(unittest.TestCase):
    """Check that custom model class names are correctly treated as people."""

    def test_mannequin_class_is_person(self):
        from suas_zr10 import model_class_roles
        self.assertEqual(model_class_roles({0: 'mannequin', 1: 'suitcase'}),
                         {0: 0, 1: 28})
        self.assertEqual(model_class_roles({4: 'person', 8: 'luggage'}),
                         {4: 0, 8: 28})

    def test_missing_person_class_rejected(self):
        from suas_zr10 import model_class_roles
        with self.assertRaisesRegex(ValueError, 'no person'):
            model_class_roles({0: 'dog', 1: 'suitcase'})

    def test_keyboard_save_key_does_not_conflict_with_manual_pitch(self):
        from suas_zr10 import KEY_DIRECTIONS
        self.assertIn(ord('s'), KEY_DIRECTIONS)  # S is backward pitch (WASD)
        self.assertNotIn(ord('p'), KEY_DIRECTIONS)  # P is save/report
        self.assertNotIn(ord('P'), KEY_DIRECTIONS)

    def test_uncertain_color_votes_stay_unknown(self):
        from suas_zr10 import ColorHistory
        history = ColorHistory()
        for name in ('red', 'blue', 'red', 'blue', 'green'):
            history.add({'shirt': {'color': name, 'fraction': 0.8,
                                    'method': 'test', 'pixels': 100}})
        self.assertEqual(history.summary()['shirt']['color'], 'unknown')



class BlueGrayRegressionTests(unittest.TestCase):
    """Realistic RGB examples: slightly blue-cast gray must not become blue."""

    def test_gray_under_blue_white_balance_cast(self):
        from suas_zr10 import analyze_rgb_pixels
        for rgb in ((110, 128, 153), (105, 125, 151), (140, 159, 181),
                    (75, 90, 112), (126, 128, 130)):
            with self.subTest(rgb=rgb):
                pixels = np.tile(np.asarray(rgb[::-1], dtype=np.uint8), (400, 1))
                result = analyze_rgb_pixels(pixels)
                self.assertEqual(result['color'], 'gray')
                self.assertEqual(result['median_rgb'], list(rgb))

    def test_blue_and_pink_are_not_washed_into_gray(self):
        from suas_zr10 import analyze_rgb_pixels
        for rgb, name in (((120, 160, 220), 'blue'),
                          ((170, 195, 225), 'blue'),
                          ((40, 80, 210), 'blue'),
                          ((130, 65, 160), 'purple'),
                          ((244, 150, 180), 'pink')):
            with self.subTest(rgb=rgb):
                pixels = np.tile(np.asarray(rgb[::-1], dtype=np.uint8), (400, 1))
                result = analyze_rgb_pixels(pixels)
                self.assertEqual(result['color'], name)

    def test_zr10_measured_black_shirt_and_blue_jeans(self):
        from suas_zr10 import analyze_rgb_pixels
        # Real median/dominant RGB triples from bench observations, repeated
        # synthetically. This is not a test on the complete original masks.
        for rgb, expected in (((32, 41, 62), 'black'), ((33, 42, 64), 'black'),
                              ((37, 63, 97), 'blue'), ((45, 73, 111), 'blue'),
                              ((87, 83, 85), 'gray')):
            with self.subTest(rgb=rgb):
                pixels = np.tile(np.asarray(rgb[::-1], dtype=np.uint8), (400, 1))
                self.assertEqual(analyze_rgb_pixels(pixels)['color'], expected)
                self.assertEqual(analyze_rgb_pixels(pixels)['median_rgb'], list(rgb))

    def test_mixture_uses_actual_pixel_counts(self):
        from suas_zr10 import analyze_rgb_pixels
        gray = np.tile(np.array((150, 128, 110), dtype=np.uint8), (320, 1))
        blue = np.tile(np.array((220, 160, 120), dtype=np.uint8), (80, 1))
        result = analyze_rgb_pixels(np.concatenate([gray, blue]))
        self.assertEqual(result['color'], 'gray')
        self.assertEqual(result['pixel_counts'].get('gray'), 320)
        self.assertEqual(result['pixel_counts'].get('blue'), 80)


class GarmentSegmentationTests(unittest.TestCase):
    """Synthetic cases: only the intended garment pixels should determine color."""

    def test_masked_gray_shirt_ignores_blue_background(self):
        # Blue throughout the scene, gray shirt mask inside the person.
        from suas_zr10 import measure_colors
        frame = np.zeros((240, 200, 3), dtype=np.uint8)
        frame[:] = (220, 80, 30)    # BGR bright blue background
        frame[65:120, 68:132] = (130, 128, 126)  # BGR gray cloth
        frame[135:213, 68:132] = (220, 90, 35)   # BGR blue pants
        person = Detection(45, 10, 155, 230, 0, 'person', .99, 7,
                           np.array([[65, 10], [135, 10], [135, 229], [65, 229]]))
        from garment_parser import GarmentMask
        shirt = GarmentMask(68, 65, 132, 120,
                            np.array([[68,65],[132,65],[132,120],[68,120]]),
                            .95, 'shirt')
        pants = GarmentMask(68, 135, 132, 213,
                            np.array([[68,135],[132,135],[132,213],[68,213]]),
                            .94, 'pants')
        got = measure_colors(frame, person, None, garment_masks={'shirt':shirt, 'pants':pants})
        self.assertEqual(got['shirt']['color'], 'gray')
        self.assertEqual(got['pants']['color'], 'blue')
        self.assertIn('garment_mask', got['shirt']['method'])

    def test_hat_only_when_explicit_mask_or_click(self):
        from suas_zr10 import measure_colors
        from garment_parser import GarmentMask
        frame = np.zeros((200, 160, 3), dtype=np.uint8)
        frame[:] = (50, 50, 50)
        frame[10:35, 55:105] = (0, 0, 255)
        person = Detection(40, 5, 120, 195, 0, 'person', .9, 7,
                           np.array([[40, 5],[120, 5],[120, 195],[40,195]]))
        self.assertNotIn('hat', measure_colors(frame, person, None))
        hat = GarmentMask(55, 10, 105, 35,
                          np.array([[55,10],[105,10],[105,35],[55,35]]), .9, 'cap')
        got = measure_colors(frame, person, None, garment_masks={'hat':hat})
        self.assertEqual(got['hat']['color'], 'red')

    def test_bbox_only_garment_predictions_rejected(self):
        from garment_parser import choose_garment_masks
        class DummyResult:
            boxes = object()
            masks = None
        self.assertEqual(choose_garment_masks(DummyResult(), (0,0), (100,100,3)), {})

    def test_garment_masks_converted_to_full_frame(self):
        from garment_parser import choose_garment_masks
        class Vec:
            def __init__(self, v): self.v=v
            def cpu(self): return self
            def int(self): return self
            def tolist(self): return self.v
        class Boxes:
            xyxy=Vec([[10,12,70,60]])
            conf=Vec([.9])
            cls=Vec([5])
        class Masks:
            xy=[np.array([[10,12],[70,12],[70,60],[10,60]])]
        class Result:
            boxes=Boxes()
            masks=Masks()
            names={5:'t-shirt'}
        got=choose_garment_masks(Result(), (100,200), (90,90,3), .5)
        self.assertEqual(got['shirt'].x1, 110)
        self.assertEqual(got['shirt'].y2, 260)
        self.assertEqual(got['shirt'].polygon[0].tolist(), [110,212])

    def test_missing_article_ages_out(self):
        h=ColorHistory()
        for _ in range(c.COLOR_MIN_OBSERVATIONS):
            h.add({'hat': {'color':'red','fraction':.9,'method':'garment_mask',
                            'dominant_rgb':[225,30,30], 'pixels':400}})
        self.assertEqual(h.summary()['hat']['color'], 'red')
        for _ in range(c.COLOR_HISTORY):
            h.add({})
        self.assertEqual(h.summary()['hat']['color'], 'unknown')

    def test_no_suitcase_does_not_copy_pants(self):
        from suas_zr10 import measure_colors
        person=Detection(20,20,100,160,0,'person',.9,7)
        frame=np.zeros((200,150,3), dtype=np.uint8)
        self.assertNotIn('suitcase', measure_colors(frame,person,None))


class PretrainedGarmentMapTests(unittest.TestCase):
    def test_semantic_clothing_labels_extract_correct_rgb_masks(self):
        from garment_parser import segmentation_labels_to_garments
        from suas_zr10 import measure_colors
        frame = np.zeros((200, 160, 3), dtype=np.uint8)
        frame[:] = (245, 50, 20)  # blue background BGR
        # Label map corresponds to a cropped selected person at x=30 y=10.
        labels = np.zeros((170, 100), dtype=np.uint8)
        labels[10:35, 25:75] = 1     # hat
        labels[40:95, 20:80] = 4     # upper-clothes
        labels[100:160, 20:80] = 6   # pants
        frame[20:45,55:105] = (25, 25, 225)   # red hat
        frame[50:105,50:110] = (130, 128, 126)  # gray shirt
        frame[110:170,50:110] = (220, 110, 35)  # blue pants
        pieces = segmentation_labels_to_garments(
            labels, {1:'Hat', 4:'Upper-clothes', 6:'Pants', 2:'Hair'}, (30,10), 90)
        self.assertEqual(set(pieces), {'hat','shirt','pants'})
        person = Detection(30, 10, 130, 180, 0,'person',.9,7)
        colors=measure_colors(frame, person, None, garment_masks=pieces)
        self.assertEqual(colors['hat']['color'], 'red')
        self.assertEqual(colors['shirt']['color'], 'gray')
        self.assertEqual(colors['pants']['color'], 'blue')

    def test_no_hat_label_does_not_invent_hat(self):
        from garment_parser import segmentation_labels_to_garments
        labels=np.full((90,100), 2, dtype=np.uint8)   # hair pixels only
        got=segmentation_labels_to_garments(labels,{2:'Hair',1:'Hat'},(0,0),90)
        self.assertNotIn('hat',got)



class SegFormerActivationTests(unittest.TestCase):
    """Regression checks without downloading the actual pretrained model."""

    def test_model_enabled_and_jetson_wheels_still_disabled(self):
        self.assertEqual(c.GARMENT_MODEL_FILE, 'hf:mattmdjaga/segformer_b2_clothes')
        self.assertFalse(c.GARMENT_ALLOW_FALLBACK)
        self.assertFalse(c.MK32_ENABLED)

    def test_semantic_holes_are_not_classified_as_shirt(self):
        from garment_parser import segmentation_labels_to_garments
        from suas_zr10 import article_pixels
        frame = np.zeros((110, 110, 3), dtype=np.uint8)
        frame[:] = (255, 0, 0)  # Blue BGR background, including hole.
        labels = np.zeros((100, 100), dtype=np.uint8)
        labels[20:80, 20:80] = 4
        labels[40:60, 40:60] = 0   # Hole that must NOT be filled.
        frame[20:80, 20:80] = (130, 130, 130)  # Gray shirt
        frame[40:60, 40:60] = (255, 0, 0)  # Blue background in opening
        garments = segmentation_labels_to_garments(labels, {4:'Upper-clothes'}, (0, 0))
        pixels, method = article_pixels(frame, garments['shirt'], (0, 0, 1, 1))
        self.assertEqual(method, 'semantic_pixel_mask')
        self.assertGreater(len(pixels), 1000)
        self.assertTrue(np.all(pixels == np.array([130, 130, 130], dtype=np.uint8)))

    def test_pixel_probability_threshold_rejects_uncertain_predictions(self):
        import torch
        from garment_parser import probabilities_to_label_map
        logits = torch.zeros((1, 18, 2, 2))
        logits[0, 4, 0, 0] = 8.0  # certain shirt
        labels = probabilities_to_label_map(logits, 0.35)
        self.assertEqual(int(labels[0, 0]), 4)
        self.assertEqual(int(labels[0, 1]), 0)
        self.assertEqual(int(labels[1, 0]), 0)

    def test_pretrained_parser_end_to_end_with_mock_model(self):
        """Exercise HF adapter and RGB path without downloading actual weights."""
        import sys
        import types
        from unittest.mock import patch
        import torch
        from garment_parser import PretrainedClothingParser
        from suas_zr10 import measure_colors

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, _):
                return cls()

            def __call__(self, images, return_tensors, size):
                # This confirms the incoming RGB frame and model input sizing.
                self.first_rgb = images[0, 0].tolist()
                self.size = size
                return {'pixel_values': torch.ones(1, 3, 8, 8)}

        class FakeModel:
            config = types.SimpleNamespace(id2label={
                0:'Background', 1:'Hat', 4:'Upper-clothes', 6:'Pants'})
            @classmethod
            def from_pretrained(cls, _):
                return cls()
            def to(self, _):
                return self
            def eval(self):
                return self
            def __call__(self, **kwargs):
                logits = torch.zeros((1, 18, 80, 60))
                logits[0, 1, 3:18, 20:35] = 12.0
                logits[0, 4, 20:45, 10:50] = 12.0
                logits[0, 6, 50:75, 10:50] = 12.0
                return types.SimpleNamespace(logits=logits)

        fake_transformers = types.ModuleType('transformers')
        fake_transformers.AutoImageProcessor = FakeProcessor
        fake_transformers.AutoModelForSemanticSegmentation = FakeModel
        frame = np.zeros((80, 60, 3), dtype=np.uint8)
        frame[:] = (10, 20, 30)
        frame[3:18, 20:35] = (0, 0, 255)  # Hat red (BGR)
        frame[20:45, 10:50] = (130, 130, 130)  # Shirt gray
        frame[50:75, 10:50] = (255, 0, 0)  # Pants blue
        person = Detection(0, 0, 60, 80, 0, 'person', 0.99, 7)
        with patch.dict(sys.modules, {'transformers': fake_transformers}):
            parser = PretrainedClothingParser('mock/hf_clothing', 'cpu', 256, .35)
            masks = parser.identify(frame, person)
        self.assertEqual(parser.processor.size, {'height': 256, 'width': 256})
        self.assertEqual(set(masks), {'shirt', 'pants', 'hat'})
        measured = measure_colors(frame, person, None, garment_masks=masks)
        self.assertEqual(measured['shirt']['color'], 'gray')
        self.assertEqual(measured['pants']['color'], 'blue')
        self.assertEqual(measured['hat']['color'], 'red')

    def test_mismatched_semantic_mask_shape_does_not_use_background(self):
        from garment_parser import GarmentMask
        from suas_zr10 import article_pixels
        g = GarmentMask(10, 10, 30, 40,
                        np.array([[10,10],[30,10],[30,40],[10,40]]),
                        0.9, 'Upper-clothes', np.ones((3, 3), dtype=np.uint8))
        pixels, method = article_pixels(np.ones((60,60,3), dtype=np.uint8),
                                        g, (0,0,1,1))
        self.assertEqual(len(pixels), 0)
        self.assertEqual(method, 'invalid_semantic_mask')


if __name__ == '__main__':
    unittest.main()

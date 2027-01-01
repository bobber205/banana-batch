import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import banana_batch as bb


class BananaBatchTests(unittest.TestCase):
    def test_cost_math_batch_is_half_standard(self):
        std = bb.compute_cost("gemini-nano-banana-3", "standard", 200, 1000, 1120)
        bat = bb.compute_cost("gemini-nano-banana-3", "batch", 200, 1000, 1120)
        self.assertAlmostEqual(bat, std * 0.5, places=6)
        self.assertAlmostEqual(std, 0.0414, places=4)
        self.assertAlmostEqual(bat, 0.0207, places=4)

    def test_build_request_attaches_chroma_style_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ref = tdir / "ref.png"
            Image.new("RGB", (8, 8), (120, 90, 60)).save(ref)
            manifest = {
                "model": "gemini-nano-banana-3",
                "style": "Style: cel.",
                "chroma": True,
                "styleReference": "ref.png",
            }
            asset = {"name": "hero", "prompt": "Draw a tortoise.", "aspectRatio": "16:9", "resolution": "2K"}
            style_part = bb.encode_image_part(ref)
            req = bb.build_generate_request(manifest, tdir, asset, style_part)
            parts = req["contents"][0]["parts"]
            self.assertEqual(len(parts), 2)
            self.assertIn("inlineData", parts[0])
            self.assertIn("#FF00FF", parts[1]["text"])
            self.assertIn("Style: cel.", parts[1]["text"])
            self.assertEqual(req["generationConfig"]["imageConfig"]["aspectRatio"], "16:9")
            self.assertEqual(req["generationConfig"]["imageConfig"]["imageSize"], "2K")

    def test_key_magenta_clears_interior_holes_and_slices_strip(self):
        # Create a 120x40 magenta canvas with 2 distinct opaque blocks (one with an interior magenta hole)
        img = Image.new("RGB", (120, 40), (255, 0, 255))
        px = img.load()
        for y in range(8, 34):
            for x in range(10, 40):
                if 18 <= x <= 26 and 16 <= y <= 24:
                    continue  # interior magenta hole
                px[x, y] = (180, 130, 70)
            for x in range(70, 105):
                px[x, y] = (180, 130, 70)

        keyed = bb.key_magenta(img)
        # Interior hole pixel must be fully transparent
        self.assertEqual(keyed.getpixel((22, 20))[3], 0)
        # Solid art pixel must be opaque
        self.assertEqual(keyed.getpixel((14, 14))[3], 255)

        sheet, fw, fh = bb.process_strip(keyed, frames=2, target_h=40)
        self.assertEqual(fh, 40)
        self.assertEqual(sheet.size[0], fw * 2)

    def test_export_from_manifest_writes_webp_and_manifest_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            raw = tdir / "art" / "raw"
            raw.mkdir(parents=True)
            im = Image.new("RGB", (60, 60), (255, 0, 255))
            for y in range(10, 50):
                for x in range(15, 45):
                    im.putpixel((x, y), (90, 140, 70))
            im.save(raw / "prop-test.jpg")

            manifest = {
                "rawDir": "art/raw",
                "outDir": "sprites",
                "assets": [{"name": "prop-test", "prompt": "x", "mode": "single", "frames": 1, "height": 40}],
            }
            out = bb.export_sprites_from_manifest(manifest, tdir)
            self.assertIn("prop-test", out)
            self.assertTrue((tdir / "sprites" / "prop-test.webp").is_file())
            saved = json.loads((tdir / "sprites" / "manifest.json").read_text())
            self.assertEqual(saved["prop-test"]["height"], 40)

    def test_music_request_and_estimate(self):
        manifest = {
            "model": "lyria-3-clip-preview",
            "instrumental": True,
            "style": "Upbeat arcade mix.",
            "tracks": [
                {"name": "t1", "prompt": "Bouncy brass funk."},
                {"name": "t2", "model": "lyria-3-pro-preview", "prompt": "Full driving synth rock."},
                {"name": "t3", "model": "lyria-4", "prompt": "Upbeat snow kart anthem."},
            ],
        }
        req = bb.build_music_request(manifest, Path("."), manifest["tracks"][0])
        self.assertEqual(req["generationConfig"]["responseModalities"], ["AUDIO", "TEXT"])
        self.assertIn("Instrumental only", req["contents"][0]["parts"][0]["text"])
        est = bb.estimate_music_manifest(manifest, manifest["tracks"])
        self.assertAlmostEqual(est["total"], 0.22, places=4)

    def test_tts_single_and_multispeaker_request(self):
        manifest = {"model": "gemini-2.5-flash-preview-tts", "voice": "Puck", "style": "Say cheerfully:"}
        single = bb.build_tts_request(manifest, {"name": "go", "text": "Ready, go!"})
        self.assertEqual(
            single["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Puck",
        )
        multi = bb.build_tts_request(
            manifest,
            {"name": "banter", "speakers": {"A": "Kore", "B": "Fenrir"}, "text": "A: Hi\nB: Yo"},
        )
        spks = multi["generationConfig"]["speechConfig"]["multiSpeakerVoiceConfig"]["speakerVoiceConfigs"]
        self.assertEqual(len(spks), 2)
        self.assertEqual(spks[0]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"], "Kore")

    def test_pcm_to_wav_wraps_raw_l16_pcm(self):
        wav = bb.pcm_to_wav(b"\x00\x00" * 240, sample_rate=24000)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav[:16])
        self.assertEqual(bb.parse_pcm_rate("audio/l16;codec=pcm;rate=24000"), 24000)

    def test_pixelize_preserves_dark_outline_and_locks_palette(self):
        # 40x40 bright red square with a 2px dark outline on transparent bg -> downscale to 10x10
        img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        px = img.load()
        for y in range(4, 36):
            for x in range(4, 36):
                is_edge = x < 6 or x >= 34 or y < 6 or y >= 34
                px[x, y] = (20, 15, 25, 255) if is_edge else (220, 45, 40, 255)
        small = bb.pixelize_rgba(img, 10, 10)
        # Edge pixel should keep the dark outline (not averaged into muddy maroon)
        er, eg, eb, ea = small.getpixel((1, 5))
        self.assertEqual(ea, 255)
        self.assertLess(er, 40)
        # Palette lock snaps strictly to given palette
        locked = bb.lock_palette(small, [(30, 24, 40), (210, 40, 36)])
        pixels = locked.get_flattened_data() if hasattr(locked, "get_flattened_data") else locked.getdata()
        unique = {p[:3] for p in pixels if p[3] > 0}
        self.assertTrue(unique.issubset({(30, 24, 40), (210, 40, 36)}))

    def test_multi_reference_images_and_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            style_ref = tdir / "style.png"
            photo_ref = tdir / "photo.png"
            Image.new("RGB", (8, 8), (10, 20, 30)).save(style_ref)
            Image.new("RGB", (8, 8), (40, 50, 60)).save(photo_ref)
            manifest = {
                "model": "gemini-nano-banana-3",
                "style": "Neo Geo pixel art.",
                "styleReference": "style.png",
            }
            asset = {
                "name": "mom-idle",
                "prompt": "Draw Mom in ready stance.",
                "references": ["photo.png"],
                "resolution": "1K",
            }
            style_parts = [bb.encode_image_part(style_ref)]
            req = bb.build_generate_request(manifest, tdir, asset, style_parts)
            parts = req["contents"][0]["parts"]
            # Image 1 = style.png, Image 2 = photo.png, Part 3 = text prompt
            self.assertEqual(len(parts), 3)
            self.assertIn("inlineData", parts[0])
            self.assertIn("inlineData", parts[1])
            self.assertIn("text", parts[2])
            self.assertNotEqual(parts[0]["inlineData"]["data"], parts[1]["inlineData"]["data"])

            # Also supports list on asset.styleReference directly
            asset_list = {
                "name": "mom-portrait",
                "prompt": "Portrait.",
                "styleReference": ["style.png", "photo.png"],
                "resolution": "1K",
            }
            req2 = bb.build_generate_request(manifest, tdir, asset_list, style_parts)
            self.assertEqual(len(req2["contents"][0]["parts"]), 3)

            # Estimator counts both references (slightly higher cost than 1 ref)
            est_two = bb.estimate_manifest(manifest, [asset])
            est_one = bb.estimate_manifest(manifest, [{"name": "solo", "prompt": "Draw Mom in ready stance.", "resolution": "1K"}])
            self.assertGreater(est_two["batch"], est_one["batch"])

    def test_mesh_estimate_and_single_vs_multiview_env(self) -> None:
        manifest = {
            "project": "demo-proj",
            "region": "us-central1",
            "job": "trellis-l4-job",
            "bucket": "demo-bucket",
            "simplify": 0.95,
            "textureSize": 1024,
            "seed": 42,
            "models": [
                {"name": "solo", "image": "export/solo.png"},
                {
                    "name": "hero-mv",
                    "images": ["export/front.png", "export/back.png", "export/side.png"],
                    "multiimageAlgo": "multidiffusion",
                },
            ],
        }
        est = bb.estimate_mesh_manifest(manifest, manifest["models"])
        self.assertEqual(len(est["rows"]), 2)
        self.assertEqual(est["rows"][0][1], "single-view")
        self.assertEqual(est["rows"][1][1], "multi-view (3)")
        self.assertGreater(est["rows"][1][3], est["rows"][0][3])

        env_single = bb.build_gcp_mesh_env(manifest["models"][0], manifest, ["in/solo_0.png"], "out/solo.glb")
        self.assertIn("INPUT_REL=in/solo_0.png", env_single)
        self.assertIn("HF_HUB_OFFLINE=1", env_single)
        self.assertFalse(env_single.startswith("^@^"))

        env_multi = bb.build_gcp_mesh_env(
            manifest["models"][1],
            manifest,
            ["in/hero-mv_0.png", "in/hero-mv_1.png", "in/hero-mv_2.png"],
            "out/hero-mv.glb",
        )
        self.assertTrue(env_multi.startswith("^@^"))
        self.assertIn("INPUT_RELS=in/hero-mv_0.png,in/hero-mv_1.png,in/hero-mv_2.png", env_multi)
        self.assertIn("MULTIIMAGE_ALGO=multidiffusion", env_multi)

    def test_mesh_cli_estimate_and_mocked_gcloud_run(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            img1 = tdir / "front.png"
            img2 = tdir / "back.png"
            img1.write_bytes(b"png1")
            img2.write_bytes(b"png2")
            mpath = tdir / "meshes.json"
            mpath.write_text(json.dumps({
                "engine": "trellis1",
                "project": "demo-proj",
                "bucket": "demo-bucket",
                "outDir": "out",
                "models": [
                    {"name": "anna-mv", "images": ["front.png", "back.png"]},
                ],
            }))

            calls = []

            def fake_run(cmd, check=False):
                calls.append(cmd)
                # When downloading output GLB, write a dummy file so stat() succeeds
                if cmd[:3] == ["gcloud", "storage", "cp"] and cmd[3].startswith("gs://"):
                    Path(cmd[4]).write_bytes(b"glTF" + b"\x00" * 16)

            with patch.object(bb.subprocess, "run", side_effect=fake_run):
                bb.main(["mesh", str(mpath), "--only", "anna-mv"])

            # 2 uploads + 1 Cloud Run execute + 1 download
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[2][:4], ["gcloud", "run", "jobs", "execute"])
            self.assertTrue(any("INPUT_RELS=in/anna-mv_0.png,in/anna-mv_1.png" in arg for arg in calls[2]))
            self.assertTrue((tdir / "out" / "anna-mv.glb").is_file())

    def test_mesh_trellis2_blackwell_batch_and_jpeg_repack(self) -> None:
        import io
        import struct
        from unittest.mock import patch
        from PIL import Image

        # Build a tiny valid GLB containing an embedded textured RGB PNG (realistic high-entropy pixels)
        import random
        rng = random.Random(42)
        png_buf = io.BytesIO()
        im = Image.frombytes("RGB", (128, 128), bytes(rng.getrandbits(8) for _ in range(128 * 128 * 3)))
        im.save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()
        bin_chunk = bytearray(png_bytes)
        while len(bin_chunk) % 4 != 0:
            bin_chunk.append(0)
        gltf_obj = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(bin_chunk)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(png_bytes)}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
        }
        jbytes = json.dumps(gltf_obj, separators=(",", ":")).encode("utf-8")
        while len(jbytes) % 4 != 0:
            jbytes += b" "
        total_len = 12 + 8 + len(jbytes) + 8 + len(bin_chunk)
        sample_glb = (
            struct.pack("<4sII", b"glTF", 2, total_len)
            + struct.pack("<I4s", len(jbytes), b"JSON")
            + jbytes
            + struct.pack("<I4s", len(bin_chunk), b"BIN\x00")
            + bytes(bin_chunk)
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "a.png").write_bytes(b"pngA")
            (tdir / "b.png").write_bytes(b"pngB")
            mpath = tdir / "meshes.json"
            mpath.write_text(json.dumps({
                "project": "demo-proj",
                "bucket": "demo-bucket",
                "outDir": "out",
                "models": [
                    {"name": "annabelle", "image": "a.png"},
                    {"name": "charles", "image": "b.png"},
                ],
            }))

            calls = []
            batch_json_uploaded = []

            def fake_run(cmd, check=False):
                calls.append(cmd)
                if cmd[:3] == ["gcloud", "storage", "cp"] and cmd[3].endswith(".banana-mesh-batch.json"):
                    batch_json_uploaded.append(json.loads(Path(cmd[3]).read_text()))
                if cmd[:3] == ["gcloud", "storage", "cp"] and cmd[3].startswith("gs://"):
                    Path(cmd[4]).write_bytes(sample_glb)

            with patch.object(bb.subprocess, "run", side_effect=fake_run):
                bb.main(["mesh", str(mpath)])

            # Default engine is trellis2 -> uses gcloud beta + trellis2-pro6000-job + clears PYTORCH_CUDA_ALLOC_CONF
            exec_cmd = next(c for c in calls if "execute" in c)
            self.assertEqual(exec_cmd[:5], ["gcloud", "beta", "run", "jobs", "execute"])
            self.assertEqual(exec_cmd[5], "trellis2-pro6000-job")
            self.assertTrue(any("PYTORCH_CUDA_ALLOC_CONF=,BATCH_JSON_REL=" in a for a in exec_cmd))

            # Batch JSON contains both kids with 1024_cascade + 100k tris + 2048 PBR
            self.assertEqual(len(batch_json_uploaded), 1)
            self.assertEqual(len(batch_json_uploaded[0]), 2)
            self.assertEqual(batch_json_uploaded[0][0]["pipeline_type"], "1024_cascade")
            self.assertEqual(batch_json_uploaded[0][0]["decimation"], 100000)
            self.assertEqual(batch_json_uploaded[0][0]["tex_size"], 2048)

            # Exported GLB automatically repacked PNG -> core glTF JPEG
            out_glb = (tdir / "out" / "annabelle.glb").read_bytes()
            jlen = struct.unpack_from("<I", out_glb, 12)[0]
            repacked = json.loads(out_glb[20 : 20 + jlen].decode("utf-8"))
            self.assertEqual(repacked["images"][0]["mimeType"], "image/jpeg")
            self.assertLess(len(out_glb), len(sample_glb))

    def test_setup_switches_api_key_and_preserves_other_vars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "alt.env"
            env_file.write_text("# comment\nGEMINI_API_KEY=old-key\nCUSTOM_FLAG=keep-me\n", encoding="utf-8")

            bb.main([
                "--env-file", str(env_file),
                "setup",
                "--api-key", "new-key-123",
                "--project", "fresh-gcp-proj",
                "--bucket", "fresh-bucket",
            ])

            text = env_file.read_text(encoding="utf-8")
            self.assertIn("GEMINI_API_KEY=new-key-123", text)
            self.assertNotIn("old-key", text)
            self.assertIn("CUSTOM_FLAG=keep-me", text)
            self.assertIn("BANANA_GCP_PROJECT=fresh-gcp-proj", text)
            self.assertIn("BANANA_GCP_BUCKET=fresh-bucket", text)

    def test_setup_gcp_plan_and_dry_run_for_new_project(self) -> None:
        plan = bb.build_setup_gcp_plan(
            project="brand-new-proj",
            region="us-central1",
            ar_repo="my-3d-repo",
            engine="trellis2",
        )
        self.assertEqual(plan["bucket"], "banana-batch-3d-brand-new-proj")
        self.assertEqual(plan["job_name"], "trellis2-pro6000-job")
        self.assertEqual(
            plan["image_uri"],
            "us-central1-docker.pkg.dev/brand-new-proj/my-3d-repo/trellis2-blackwell:latest",
        )
        deploy_step = plan["steps"][-1]
        self.assertEqual(deploy_step["cmd"][:5], ["gcloud", "beta", "run", "jobs", "deploy"])
        self.assertIn("--gpu=0.5", deploy_step["cmd"])
        self.assertIn("--gpu-type=nvidia-rtx-pro-6000", deploy_step["cmd"])
        self.assertIn("--set-env-vars=PYTORCH_CUDA_ALLOC_CONF=", deploy_step["cmd"])

        # --dry-run succeeds offline without calling gcloud
        bb.main(["setup-gcp", "--project", "brand-new-proj", "--dry-run"])

    def test_mesh_pixal3d_engine_env_estimate_and_setup_plan(self) -> None:
        from unittest.mock import patch

        self.assertEqual(bb.resolve_mesh_engine({}, cli_job="pixal3d-pro6000-job"), "pixal3d")
        manifest = {
            "engine": "pixal3d",
            "project": "demo-proj",
            "bucket": "demo-bucket",
            "resolution": 1536,
            "models": [{"name": "hero-armor", "image": "hero.jpg"}],
        }
        est = bb.estimate_mesh_manifest(manifest, manifest["models"])
        self.assertEqual(est["engine"], "pixal3d")
        self.assertEqual(est["rows"][0][1], "1536 single")

        env = bb.build_gcp_mesh_env(manifest["models"][0], manifest, ["in/hero_0.jpg"], "out/hero.glb")
        self.assertIn("MODE=single", env)
        self.assertIn("RESOLUTION=1536", env)
        self.assertIn("MANUAL_FOV_DEG=40.0", env)
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF=", env)

        plan = bb.build_setup_gcp_plan(project="demo-proj", engine="pixal3d")
        self.assertEqual(plan["job_name"], "pixal3d-pro6000-job")
        self.assertIn("pixal3d-blackwell:latest", plan["image_uri"])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "hero.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            mpath = tdir / "meshes.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            calls = []

            def fake_run(cmd, check=False, **kwargs):
                calls.append(cmd)
                if cmd[:3] == ["gcloud", "storage", "cp"] and cmd[3].startswith("gs://"):
                    Path(cmd[4]).write_bytes(b"glTF-dummy")

            with patch.object(bb.subprocess, "run", side_effect=fake_run):
                bb.main(["mesh", str(mpath), "--no-jpeg"])

            exec_cmd = [c for c in calls if "execute" in c][0]
            self.assertEqual(exec_cmd[:6], ["gcloud", "beta", "run", "jobs", "execute", "pixal3d-pro6000-job"])
            self.assertTrue((tdir / "models" / "hero-armor.glb").exists())

    def test_mesh_status_and_monitor_snapshot(self) -> None:
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, returncode=0, stdout="", stderr=""):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = stderr

        execs_json = json.dumps([
            {
                "metadata": {"name": "trellis2-pro6000-job-abc12", "creationTimestamp": "2026-12-26T00:00:00Z"},
                "status": {
                    "startTime": "2026-12-26T00:00:00Z",
                    "completionTime": "2026-12-26T00:05:00Z",
                    "conditions": [{"type": "Completed", "status": "True"}],
                },
            }
        ])
        builds_json = json.dumps([
            {
                "id": "build-12345678",
                "status": "SUCCESS",
                "startTime": "2026-12-26T00:00:00Z",
                "finishTime": "2026-12-26T00:10:00Z",
                "images": ["us-central1-docker.pkg.dev/demo/repo/trellis2-blackwell:latest"],
                "logUrl": "https://console.cloud.google.com/cloud-build/builds/build-12345678",
            }
        ])

        def fake_run(cmd, capture_output=False, text=False, check=False):
            if "executions" in cmd:
                if "trellis2-pro6000-job" in " ".join(cmd):
                    return FakeProc(0, execs_json)
                return FakeProc(0, "[]")
            if "logging" in cmd:
                return FakeProc(0, "2026-12-26T00:04:00Z\t[2/5] Done prop-launch-bridge\n2026-12-26T00:01:00Z\tGCSFuse Config noise\n")
            if "builds" in cmd:
                return FakeProc(0, builds_json)
            return FakeProc(0, "")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / ".banana-batch-job.json").write_text(
                json.dumps({"jobName": "batches/demo123", "model": "gemini-nano-banana-3"}),
                encoding="utf-8",
            )
            with patch.object(bb.subprocess, "run", side_effect=fake_run):
                st = bb.fetch_gcp_mesh_status("demo-proj", "us-central1", "trellis2-pro6000-job", "trellis2")
                self.assertEqual(len(st["executions"]), 1)
                self.assertEqual(st["executions"][0]["state"], "SUCCEEDED")
                self.assertAlmostEqual(st["executions"][0]["durationSec"], 300.0, places=1)
                self.assertAlmostEqual(st["executions"][0]["estCost"], 300.0 * bb.MESH_ENGINES["trellis2"]["rate_per_sec"], places=4)
                # GCSFuse config noise is filtered out, real progress log kept
                self.assertEqual(len(st["logs"]), 1)
                self.assertIn("prop-launch-bridge", st["logs"][0])

                # CLI command runs cleanly
                bb.main(["mesh-status", "--project", "demo-proj", "--limit", "2", "--logs", "5"])

                # Monitor snapshot combines GPU jobs, Cloud Builds, and local 2D batch files
                snap = bb.collect_monitor_snapshot("demo-proj", "us-central1", tdir)
                self.assertEqual(len(snap["gpuJobs"]), 1)
                self.assertEqual(len(snap["builds"]), 1)
                self.assertEqual(snap["builds"][0]["image"], "trellis2-blackwell:latest")
                self.assertEqual(len(snap["localBatches"]), 1)
                self.assertEqual(snap["localBatches"][0]["job"], "batches/demo123")

    def test_retopo_bake_script_and_cli(self) -> None:
        from unittest.mock import patch

        script = bb.build_retopo_bake_script(
            Path("/tmp/in.glb"),
            Path("/tmp/out.glb"),
            target_faces=4200,
            tex_size=1024,
            symmetry=True,
            ao_strength=0.25,
            normal_strength=0.9,
            samples=12,
        )
        self.assertIn("quadriflow_remesh", script)
        self.assertIn("use_mesh_symmetry=use_symmetry", script)
        self.assertIn("use_symmetry = True", script)
        self.assertIn("target_faces = 4200", script)
        self.assertIn('m_in.default_value = 0.0', script)
        self.assertIn('bake(type="NORMAL")', script)
        self.assertIn('bake(type="ROUGHNESS")', script)
        self.assertIn('bake(type="AO")', script)
        self.assertIn("BANANA_RETOPO_RESULT:", script)

        clean_script = bb.build_retopo_bake_script(
            Path("/tmp/tree.glb"),
            Path("/tmp/tree_lod0.glb"),
            target_faces=14000,
            clean_albedo=True,
        )
        self.assertIn("clean_albedo = True", clean_script)
        self.assertIn("ao_strength = 0.0", clean_script)
        self.assertIn("normal_strength = 0.0", clean_script)

        # CLI `banana-batch retopo` single-file flow with mocked Blender
        class FakeProc:
            def __init__(self, stdout: str):
                self.returncode = 0
                self.stdout = stdout
                self.stderr = ""

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "hero.glb"
            dst = tdir / "hero_low.glb"
            src.write_bytes(b"glTF" + b"\x00" * 2048)

            def fake_blender(cmd, capture_output=False, text=False, check=False):
                dst.write_bytes(b"glTF" + b"\x00" * 512)
                return FakeProc('BANANA_RETOPO_RESULT:{"mode":"quadriflow","high_tris":95000,"low_tris":6800}\n')

            with patch.object(bb, "find_blender_binary", return_value="/usr/bin/blender"):
                with patch.object(bb.subprocess, "run", side_effect=fake_blender) as m_run:
                    bb.main([
                        "retopo",
                        str(src),
                        "-o",
                        str(dst),
                        "--target-faces",
                        "3400",
                        "--symmetry",
                        "--tex-size",
                        "1024",
                        "--no-qa",
                    ])
                    self.assertTrue(dst.is_file())
                    self.assertEqual(m_run.call_count, 1)
                    called_cmd = m_run.call_args[0][0]
                    self.assertEqual(called_cmd[0], "/usr/bin/blender")
                    self.assertIn("--background", called_cmd)

    def test_opencv_qa_metrics_and_defect_crop(self) -> None:
        import numpy as np

        # Identical 128x128 synthetic RGBA renders -> IoU 1.0, 0% defect
        ref = np.zeros((128, 128, 4), dtype=np.uint8)
        ref[24:104, 24:104] = (80, 160, 220, 255)
        cand_same = ref.copy()
        r_same = bb.analyze_qa_pair_cv2(ref, cand_same)
        self.assertAlmostEqual(r_same["iou"], 1.0, places=4)
        self.assertAlmostEqual(r_same["mean_diff"], 0.0, places=2)
        self.assertAlmostEqual(r_same["defect_pct"], 0.0, places=2)

        # Introduce a 16x16 black bake-miss defect patch -> detected & localized
        cand_bad = ref.copy()
        cand_bad[40:56, 60:76, :3] = (0, 0, 0)
        r_bad = bb.analyze_qa_pair_cv2(ref, cand_bad)
        self.assertAlmostEqual(r_bad["iou"], 1.0, places=4)
        self.assertGreater(r_bad["defect_pct"], 3.5)
        self.assertEqual(r_bad["worst_cluster_px"], 256)
        x0, y0, x1, y1 = r_bad["crop_box"]
        self.assertLessEqual(x0, 60)
        self.assertGreaterEqual(x1, 76)
        self.assertLessEqual(y0, 40)
        self.assertGreaterEqual(y1, 56)


if __name__ == "__main__":
    unittest.main()

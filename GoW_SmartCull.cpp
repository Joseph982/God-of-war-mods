/*
 * GoW_SmartCull - ReShade add-on for God of War (2018) on PC (DirectX 11)
 *
 * What it does
 *   1. Occlusion culling (F8): scene draws that the GPU itself reported as completely hidden
 *      (0 samples passed the depth test) for many frames in a row are skipped. Skipped draws are
 *      re-tested every few frames, so anything that becomes visible comes back right away.
 *   2. Shadow-map skipping (F9): skips draws into shadow-map depth buffers (depth only, never used
 *      together with a colour target, square or array texture). Everything else is left alone.
 *   3. F10 writes a diagnostics dump to ReShade.log (every depth buffer seen, stats, state).
 *
 * What it does NOT do
 *   - Work outside Direct3D 11. Under Vulkan (for example the DXVK mod) or D3D12 it loads but
 *     stays inactive (one long low beep on F8/F9/F10, and a line in ReShade.log).
 *   - It cannot reduce the game's own CPU work (animation, physics, AI): that runs before any
 *     graphics call. It only saves GPU work, plus the driver cost of the draw calls it skips.
 *   - It never removes effects on purpose. Only draws the GPU measured as fully hidden are
 *     skipped, and only large non-instanced geometry. UI and post-processing are never touched.
 *   - A mesh that is drawn more than once per frame (trees, rocks, crowds) is never culled, because
 *     the graphics API cannot tell the copies apart. Only one-off meshes (terrain chunks, buildings,
 *     big props) are eligible. This is the main reason it can't remove the "wrong" object.
 *   - Honest limit: the GPU answers one to a few frames late, so something that was hidden and
 *     suddenly becomes visible can appear a few frames late. The pause rules below keep that rare.
 *
 * Safety design
 *   - Culling starts OFF (dry-run): it only measures and logs how many draws WOULD be culled.
 *   - Nothing is culled during the first 300 frames, or when the draw order looks unstable
 *     (camera cut, loading, scene change), or when too many hidden draws suddenly become visible
 *     (fast camera movement). In those cases every cull flag is cleared and drawing is normal.
 *   - A hard cap on how many draws can be culled in one frame.
 *
 * Optional settings go in ReShade.ini (same folder as GoW.exe), section [SmartCull]:
 *   MinIndexCount=600     smaller meshes are never culled
 *   FramesRequired=10     consecutive hidden frames before a draw may be culled
 *   RetestInterval=2      a culled draw is drawn again (and re-tested) every N frames
 *   MaxCullPercent=50     safety cap, share of eligible draws that may be culled per frame
 *   ChurnLimit=6          this many draws becoming visible in one frame pauses culling
 *   WarmupFrames=300
 *   ShadowStrict=1        1 = only skip square/array depth-only buffers, 0 = any depth-only buffer
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <reshade.hpp>

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <unordered_map>

using namespace reshade::api;

namespace
{
	constexpr uint32_t kHeapCount = 4;
	constexpr uint32_t kQueriesPerHeap = 4096;
	constexpr uint32_t kKeyF8 = 0x77, kKeyF9 = 0x78, kKeyF10 = 0x79;

	struct Settings
	{
		uint32_t min_index_count = 600;
		uint32_t frames_required = 10;
		uint32_t retest_interval = 2;
		uint32_t max_cull_percent = 50;
		uint32_t churn_limit = 6;
		uint32_t warmup_frames = 300;
		uint32_t shadow_strict = 1;
	} cfg;

	struct Entry
	{
		uint16_t streak = 0;       // consecutive frames the GPU reported this draw as fully hidden
		uint16_t since_probe = 0;
		bool culled = false;
		uint32_t last_seen = 0;
		uint32_t frame_seen = 0xFFFFFFFFu;   // frame of the most recent draw with this identity
		uint32_t repeat_until = 0;           // mesh is drawn several times per frame -> never culled
	};

	struct DepthInfo
	{
		uint32_t w = 0, h = 0, layers = 1;
		uint32_t first_seen = 0, last_seen = 0;
		bool with_color = false;   // ever bound together with a colour target => scene depth
		uint32_t draws = 0, draws_last = 0;
	};

	struct HeapSlot
	{
		query_heap heap = {};
		uint32_t used = 0;
		uint32_t read_next = 0;
		bool pending = false;
		uint64_t keys[kQueriesPerHeap] = {};
	};

	struct Stats
	{
		uint64_t frames = 0, eligible = 0, matched = 0, would_cull = 0, culled = 0, probes = 0,
		         shadow_skipped = 0, unknown_results = 0, no_capacity = 0, uncull_events = 0;
	};

	std::mutex g_mutex;
	std::atomic<command_list *> g_imm { nullptr };   // only the immediate context is ever touched
	device *g_device = nullptr;

	HeapSlot g_heaps[kHeapCount];
	uint32_t g_cur_heap = 0;
	bool g_heaps_ready = false, g_heaps_failed = false;
	bool g_query_open = false;
	uint32_t g_open_slot = 0;

	uint32_t g_frame = 0, g_pause_until = 0, g_pauses = 0;
	double g_match_avg = -1.0;   // running average of "how many draws look like last frame"
	bool g_cull_on = false, g_shadow_on = false;

	// Current render pass state
	uint32_t g_rtv_count = 0;
	bool g_has_dsv = false, g_pass_shadow = false;
	uint64_t g_dsv_res = 0;
	uint64_t g_vs = 0, g_ps = 0, g_vb0 = 0, g_vb0_off = 0, g_ib = 0, g_ib_off = 0;

	std::unordered_map<uint64_t, Entry> g_entries;
	std::unordered_map<uint64_t, DepthInfo> g_depth;

	Stats g_frame_st, g_acc;

	void log_msg(reshade::log::level lv, const char *fmt, ...)
	{
		char buf[600];
		va_list ap;
		va_start(ap, fmt);
		vsnprintf(buf, sizeof(buf), fmt, ap);
		va_end(ap);
		reshade::log::message(lv, buf);
	}

	inline uint64_t mix(uint64_t h, uint64_t v)
	{
		h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
		return h;
	}

	bool shadow_like(const DepthInfo &d)
	{
		if (g_frame < cfg.warmup_frames || d.with_color) return false;
		if (g_frame - d.first_seen < cfg.warmup_frames) return false;
		if (cfg.shadow_strict)
			return d.w >= 512 && d.h >= 512 && (d.w == d.h || d.layers > 1);
		return true;
	}

	bool cull_allowed() { return g_frame >= cfg.warmup_frames && g_frame >= g_pause_until; }

	void clear_cull_flags()
	{
		for (auto &kv : g_entries) { kv.second.culled = false; kv.second.streak = 0; kv.second.since_probe = 0; }
	}

	void pause_culling(uint32_t frames, const char *why)
	{
		g_pause_until = g_frame + frames;
		clear_cull_flags();
		++g_pauses;
		log_msg(reshade::log::level::debug, "SmartCull: culling paused for %u frames (%s)", frames, why);
	}

	void close_query(command_list *cl)
	{
		if (!g_query_open) return;
		cl->end_query(g_heaps[g_cur_heap].heap, query_type::binary_occlusion, g_open_slot);
		g_query_open = false;
	}

	bool ensure_heaps()
	{
		if (g_heaps_ready) return true;
		if (g_heaps_failed || g_device == nullptr) return false;
		for (uint32_t i = 0; i < kHeapCount; ++i)
		{
			if (!g_device->create_query_heap(query_type::binary_occlusion, kQueriesPerHeap, &g_heaps[i].heap))
			{
				for (uint32_t j = 0; j < i; ++j) { g_device->destroy_query_heap(g_heaps[j].heap); g_heaps[j].heap = {}; }
				g_heaps_failed = true;
				log_msg(reshade::log::level::error, "SmartCull: could not create occlusion query heaps, culling disabled (shadow skip still works).");
				return false;
			}
		}
		g_heaps_ready = true;
		return true;
	}

	void apply_result(uint64_t key, uint32_t samples)
	{
		const auto it = g_entries.find(key);
		if (it == g_entries.end()) return;
		Entry &e = it->second;
		if (samples != 0)
		{
			if (e.culled) ++g_frame_st.uncull_events;
			e.streak = 0; e.culled = false; e.since_probe = 0;
		}
		else
		{
			if (e.streak < 0xFFFF) ++e.streak;
			if (e.streak >= cfg.frames_required) e.culled = true;
		}
	}

	void poll_heap(HeapSlot &h)
	{
		if (!h.pending) return;
		while (h.read_next < h.used)
		{
			uint32_t samples = 0;
			// Returns false while the GPU has not finished that query yet -> try again next frame.
			if (!g_device->get_query_heap_results(h.heap, query_type::binary_occlusion, h.read_next, 1, &samples, sizeof(samples)))
				break;
			apply_result(h.keys[h.read_next], samples);
			++h.read_next;
		}
		if (h.read_next >= h.used) h.pending = false;
	}

	void dump_info()
	{
		log_msg(reshade::log::level::info, "SmartCull: frame=%u culling=%s shadow_skip=%s entries=%zu pauses=%u",
			g_frame, g_cull_on ? "ON" : "OFF(dry-run)", g_shadow_on ? "ON" : "OFF", g_entries.size(), g_pauses);
		for (const auto &kv : g_depth)
		{
			const DepthInfo &d = kv.second;
			log_msg(reshade::log::level::info, "SmartCull: depth 0x%llx %ux%ux%u with_color=%d draws_last_frame=%u shadow_like=%d",
				static_cast<unsigned long long>(kv.first), d.w, d.h, d.layers, d.with_color ? 1 : 0, d.draws_last, shadow_like(d) ? 1 : 0);
		}
	}

	void log_stats()
	{
		if (g_acc.frames == 0) return;
		const double f = static_cast<double>(g_acc.frames);
		log_msg(reshade::log::level::info,
			"SmartCull avg/frame: eligible=%.0f %s=%.1f probes=%.1f shadow_skipped=%.0f | pauses=%u unknown=%llu no_capacity=%llu",
			g_acc.eligible / f, g_cull_on ? "culled" : "would_cull(dry-run)",
			(g_cull_on ? g_acc.culled : g_acc.would_cull) / f, g_acc.probes / f, g_acc.shadow_skipped / f,
			g_pauses, static_cast<unsigned long long>(g_acc.unknown_results), static_cast<unsigned long long>(g_acc.no_capacity));
		g_acc = Stats();
	}

	// ------------------------------------------------------------------------------------------
	// Events
	// ------------------------------------------------------------------------------------------

	void on_bind_render_targets(command_list *cl, uint32_t count, const resource_view *rtvs, resource_view dsv)
	{
		if (cl != g_imm.load(std::memory_order_relaxed)) return;
		std::lock_guard<std::mutex> lock(g_mutex);
		if (g_device == nullptr) return;
		close_query(cl);

		uint32_t n = 0;
		for (uint32_t i = 0; i < count; ++i)
			if (rtvs[i].handle != 0) ++n;
		g_rtv_count = n;
		g_has_dsv = dsv.handle != 0;
		g_dsv_res = 0;
		g_pass_shadow = false;

		if (g_has_dsv)
		{
			g_dsv_res = g_device->get_resource_from_view(dsv).handle;
			auto it = g_depth.find(g_dsv_res);
			if (it == g_depth.end())
			{
				const resource_desc desc = g_device->get_resource_desc(resource { g_dsv_res });
				DepthInfo d;
				d.w = desc.texture.width; d.h = desc.texture.height; d.layers = desc.texture.depth_or_layers;
				d.first_seen = g_frame;
				it = g_depth.emplace(g_dsv_res, d).first;
			}
			it->second.last_seen = g_frame;
			if (n > 0) it->second.with_color = true;
			g_pass_shadow = (n == 0) && shadow_like(it->second);
		}
	}

	void on_bind_pipeline(command_list *cl, pipeline_stage stages, pipeline p)
	{
		if (cl != g_imm.load(std::memory_order_relaxed)) return;
		std::lock_guard<std::mutex> lock(g_mutex);
		if ((stages & pipeline_stage::vertex_shader) != 0) g_vs = p.handle;
		if ((stages & pipeline_stage::pixel_shader) != 0) g_ps = p.handle;
	}

	void on_bind_vertex_buffers(command_list *cl, uint32_t first, uint32_t count, const resource *buffers, const uint64_t *offsets, const uint32_t *)
	{
		if (cl != g_imm.load(std::memory_order_relaxed)) return;
		std::lock_guard<std::mutex> lock(g_mutex);
		if (first == 0 && count > 0) { g_vb0 = buffers[0].handle; g_vb0_off = offsets[0]; }
	}

	void on_bind_index_buffer(command_list *cl, resource buffer, uint64_t offset, uint32_t)
	{
		if (cl != g_imm.load(std::memory_order_relaxed)) return;
		std::lock_guard<std::mutex> lock(g_mutex);
		g_ib = buffer.handle; g_ib_off = offset;
	}

	// Returns true to SKIP the draw call.
	bool handle_draw(command_list *cl, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset)
	{
		if (cl != g_imm.load(std::memory_order_relaxed)) return false;
		std::lock_guard<std::mutex> lock(g_mutex);
		close_query(cl);   // the previous draw's query ends right before this one starts

		// --- depth-only passes: optional shadow-map skipping, never culled ---
		if (g_has_dsv && g_rtv_count == 0)
		{
			const auto it = g_depth.find(g_dsv_res);
			if (it != g_depth.end()) ++it->second.draws;
			if (g_shadow_on && g_pass_shadow) { ++g_frame_st.shadow_skipped; return true; }
			return false;
		}

		// --- occlusion culling: only large, non-instanced, indexed geometry in passes with depth ---
		if (!g_has_dsv || !g_heaps_ready || instance_count != 1 || index_count < cfg.min_index_count) return false;

		++g_frame_st.eligible;
		// Identity = which mesh, with which shaders, into which depth buffer. It deliberately does not
		// depend on draw order, so objects entering or leaving view do not disturb other draws.
		uint64_t key = 0x51ED270B;
		key = mix(key, g_vs); key = mix(key, g_ps);
		key = mix(key, g_vb0); key = mix(key, g_vb0_off);
		key = mix(key, g_ib); key = mix(key, g_ib_off);
		key = mix(key, index_count); key = mix(key, first_index);
		key = mix(key, static_cast<uint32_t>(vertex_offset)); key = mix(key, g_dsv_res);

		const auto ins = g_entries.try_emplace(key);
		Entry &e = ins.first->second;
		if (!ins.second) ++g_frame_st.matched;   // seen in an earlier frame -> frame looks familiar
		if (!ins.second && e.frame_seen == g_frame)
		{
			// The same mesh is drawn more than once this frame (trees, rocks, crowds...). From the API we
			// cannot tell the copies apart, so one copy's "hidden" result could wrongly hide another.
			// Such meshes are never culled and never measured.
			e.repeat_until = g_frame + 600;
			e.culled = false; e.streak = 0; e.since_probe = 0;
		}
		e.frame_seen = g_frame;
		e.last_seen = g_frame;
		if (e.repeat_until > g_frame) return false;

		if (e.culled)
		{
			if (g_cull_on && cull_allowed())
			{
				if (++e.since_probe < cfg.retest_interval) { ++g_frame_st.culled; return true; }
				e.since_probe = 0;   // probe frame: draw it again and measure it
				++g_frame_st.probes;
			}
			else
				++g_frame_st.would_cull;   // dry-run: only counted, still drawn
		}

		HeapSlot &h = g_heaps[g_cur_heap];
		if (h.used >= kQueriesPerHeap)
		{
			// No room to measure this draw: never leave a draw culled that we cannot re-test.
			e.culled = false; e.streak = 0;
			++g_frame_st.no_capacity;
			return false;
		}
		const uint32_t slot = h.used++;
		h.keys[slot] = key;
		cl->begin_query(h.heap, query_type::binary_occlusion, slot);
		g_query_open = true;
		g_open_slot = slot;
		return false;
	}

	bool on_draw(command_list *cl, uint32_t, uint32_t instance_count, uint32_t, uint32_t)
	{
		return handle_draw(cl, 0, instance_count, 0, 0);
	}

	bool on_draw_indexed(command_list *cl, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset, uint32_t)
	{
		return handle_draw(cl, index_count, instance_count, first_index, vertex_offset);
	}

	void on_present(command_queue *queue, swapchain *, const rect *, const rect *, uint32_t, const rect *)
	{
		if ((queue->get_type() & command_queue_type::graphics) == 0) return;
		command_list *const imm = queue->get_immediate_command_list();
		if (imm == nullptr)
		{
			// Vulkan and Direct3D 12 have no immediate context. This add-on is built around Direct3D 11.
			static bool warned = false;
			if (!warned)
			{
				warned = true;
				log_msg(reshade::log::level::error, "SmartCull: this graphics API has no immediate context (Vulkan or D3D12?). The add-on is INACTIVE and only works on Direct3D 11.");
			}
			return;
		}

		std::lock_guard<std::mutex> lock(g_mutex);
		if (g_imm.load() != imm)
		{
			g_device = queue->get_device();
			g_imm.store(imm);
			if (!ensure_heaps() && !g_heaps_failed) return;
		}
		if (!g_heaps_ready) ensure_heaps();

		if (g_heaps_ready) close_query(imm);

		// ---- finish this frame ----
		HeapSlot &cur = g_heaps[g_cur_heap];
		cur.pending = cur.used > 0;
		cur.read_next = 0;

		if (g_heaps_ready)
		{
			// Collect results of older frames, oldest first. Unfinished ones are tried again next frame.
			for (uint32_t k = kHeapCount - 1; k > 0; --k)
				poll_heap(g_heaps[(g_cur_heap + kHeapCount - k) % kHeapCount]);
		}

		// ---- safety guards ----
		if (g_frame_st.eligible >= 50)
		{
			// A sudden drop in "this frame looks like the last one" means a camera cut, loading or a scene change.
			const double ratio = static_cast<double>(g_frame_st.matched) / static_cast<double>(g_frame_st.eligible);
			const bool sudden_change = g_match_avg >= 0.0 && ratio < g_match_avg - 0.20;
			g_match_avg = g_match_avg < 0.0 ? ratio : g_match_avg * 0.9 + ratio * 0.1;
			if (sudden_change)
				pause_culling(10, "scene changed suddenly: camera cut / loading");
			else if (g_frame_st.culled * 100 > g_frame_st.eligible * cfg.max_cull_percent)
				pause_culling(30, "too many draws culled in one frame");
		}
		if (g_frame_st.uncull_events >= cfg.churn_limit)
			pause_culling(20, "many hidden draws became visible: fast camera movement");

		for (auto &kv : g_depth) { kv.second.draws_last = kv.second.draws; kv.second.draws = 0; }

		// ---- roll statistics ----
		g_acc.frames += 1;
		g_acc.eligible += g_frame_st.eligible;
		g_acc.would_cull += g_frame_st.would_cull;
		g_acc.culled += g_frame_st.culled;
		g_acc.probes += g_frame_st.probes;
		g_acc.shadow_skipped += g_frame_st.shadow_skipped;
		g_acc.no_capacity += g_frame_st.no_capacity;
		g_frame_st = Stats();

		// ---- housekeeping ----
		if (g_frame % 600 == 599)
		{
			for (auto it = g_entries.begin(); it != g_entries.end();)
				it = (g_frame - it->second.last_seen > 300) ? g_entries.erase(it) : std::next(it);
			for (auto it = g_depth.begin(); it != g_depth.end();)
				it = (g_frame - it->second.last_seen > 1200) ? g_depth.erase(it) : std::next(it);
			log_stats();
		}

		// ---- start next frame ----
		g_cur_heap = (g_cur_heap + 1) % kHeapCount;
		HeapSlot &next = g_heaps[g_cur_heap];
		if (next.pending) g_acc.unknown_results += next.used - next.read_next;   // GPU too slow: treat as visible
		next.pending = false; next.used = 0; next.read_next = 0;
		++g_frame;
	}

	void on_reshade_present(effect_runtime *runtime)
	{
		if (g_imm.load() == nullptr)
		{
			// Not running on Direct3D 11: say so honestly instead of pretending a toggle did something.
			if (runtime->is_key_pressed(kKeyF8) || runtime->is_key_pressed(kKeyF9) || runtime->is_key_pressed(kKeyF10))
				Beep(300, 250);   // one long, very low beep = add-on inactive
			return;
		}

		bool beep_on = false, beep = false;
		{
			std::lock_guard<std::mutex> lock(g_mutex);
			if (runtime->is_key_pressed(kKeyF8))
			{
				g_cull_on = !g_cull_on;
				if (!g_cull_on) clear_cull_flags();
				beep = true; beep_on = g_cull_on;
				log_msg(reshade::log::level::info, "SmartCull: occlusion culling %s", g_cull_on ? "ON" : "OFF (dry-run, measuring only)");
				log_stats();
			}
			if (runtime->is_key_pressed(kKeyF9))
			{
				g_shadow_on = !g_shadow_on;
				beep = true; beep_on = g_shadow_on;
				log_msg(reshade::log::level::info, "SmartCull: shadow-map skipping %s", g_shadow_on ? "ON" : "OFF");
			}
			if (runtime->is_key_pressed(kKeyF10))
			{
				dump_info();
				log_stats();
			}
		}
		if (beep) Beep(beep_on ? 1200 : 600, 60);   // high beep = turned on, low beep = turned off
	}

	void on_destroy_device(device *dev)
	{
		std::lock_guard<std::mutex> lock(g_mutex);
		if (dev != g_device) return;
		for (auto &h : g_heaps)
		{
			if (h.heap.handle != 0) dev->destroy_query_heap(h.heap);
			h.heap = {}; h.used = 0; h.read_next = 0; h.pending = false;
		}
		g_heaps_ready = false; g_heaps_failed = false; g_query_open = false;
		g_imm.store(nullptr); g_device = nullptr;
		g_entries.clear(); g_depth.clear();
		g_rtv_count = 0; g_has_dsv = false; g_pass_shadow = false; g_dsv_res = 0;
	}

	void read_setting(const char *key, uint32_t &value)
	{
		int v = 0;
		if (reshade::get_config_value(nullptr, "SmartCull", key, v) && v >= 0)
			value = static_cast<uint32_t>(v);
	}

	void load_config()
	{
		read_setting("MinIndexCount", cfg.min_index_count);
		read_setting("FramesRequired", cfg.frames_required);
		read_setting("RetestInterval", cfg.retest_interval);
		read_setting("MaxCullPercent", cfg.max_cull_percent);
		read_setting("ChurnLimit", cfg.churn_limit);
		read_setting("WarmupFrames", cfg.warmup_frames);
		read_setting("ShadowStrict", cfg.shadow_strict);
		if (cfg.retest_interval < 2) cfg.retest_interval = 2;
		if (cfg.frames_required < 3) cfg.frames_required = 3;
		if (cfg.max_cull_percent > 90) cfg.max_cull_percent = 90;
	}
}

extern "C" __declspec(dllexport) const char *NAME = "God of War Smart Cull";
extern "C" __declspec(dllexport) const char *DESCRIPTION =
	"Conservative GPU-occlusion culling (F8) and shadow-map skipping (F9) for God of War 2018. F10 = diagnostics in ReShade.log.";

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
	switch (reason)
	{
	case DLL_PROCESS_ATTACH:
		if (!reshade::register_addon(module))
			return FALSE;
		load_config();
		reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(on_bind_render_targets);
		reshade::register_event<reshade::addon_event::bind_pipeline>(on_bind_pipeline);
		reshade::register_event<reshade::addon_event::bind_vertex_buffers>(on_bind_vertex_buffers);
		reshade::register_event<reshade::addon_event::bind_index_buffer>(on_bind_index_buffer);
		reshade::register_event<reshade::addon_event::draw>(on_draw);
		reshade::register_event<reshade::addon_event::draw_indexed>(on_draw_indexed);
		reshade::register_event<reshade::addon_event::present>(on_present);
		reshade::register_event<reshade::addon_event::reshade_present>(on_reshade_present);
		reshade::register_event<reshade::addon_event::destroy_device>(on_destroy_device);
		break;
	case DLL_PROCESS_DETACH:
		reshade::unregister_addon(module);
		break;
	}
	return TRUE;
}

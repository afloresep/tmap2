#include <mutex>
#include "layout.hpp"

#include "untangle.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

// OGDF includes
#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/basic/PreprocessorLayout.h>
#include <ogdf/basic/basic.h>
#include <ogdf/basic/extended_graph_alg.h>
#include <ogdf/basic/simple_graph_alg.h>
#include <ogdf/energybased/FastMultipoleEmbedder.h>
#include <ogdf/basic/LayoutModule.h>
#include <ogdf/energybased/multilevel_mixer/BarycenterPlacer.h>
#include <ogdf/energybased/multilevel_mixer/CirclePlacer.h>
#include <ogdf/energybased/multilevel_mixer/EdgeCoverMerger.h>
#include <ogdf/energybased/multilevel_mixer/IndependentSetMerger.h>
#include <ogdf/energybased/multilevel_mixer/LocalBiconnectedMerger.h>
#include <ogdf/energybased/multilevel_mixer/MedianPlacer.h>
#include <ogdf/energybased/multilevel_mixer/ModularMultilevelMixer.h>
#include <ogdf/energybased/multilevel_mixer/MultilevelGraph.h>
#include <ogdf/energybased/multilevel_mixer/RandomPlacer.h>
#include <ogdf/energybased/multilevel_mixer/ScalingLayout.h>
#include <ogdf/energybased/multilevel_mixer/SolarMerger.h>
#include <ogdf/energybased/multilevel_mixer/SolarPlacer.h>
#include <ogdf/energybased/multilevel_mixer/ZeroPlacer.h>
#include <ogdf/graphalg/steiner_tree/EdgeWeightedGraph.h>
#include <ogdf/packing/ComponentSplitterLayout.h>
#include <ogdf/packing/TileToRowsCCPacker.h>

namespace tmap {

namespace {

// Convert our Placer enum to OGDF InitialPlacer
ogdf::InitialPlacer* create_placer(Placer p) {
    switch (p) {
        case Placer::Barycenter: return new ogdf::BarycenterPlacer();
        case Placer::Solar:      return new ogdf::SolarPlacer();
        case Placer::Circle:     return new ogdf::CirclePlacer();
        case Placer::Median:     return new ogdf::MedianPlacer();
        case Placer::Random:     return new ogdf::RandomPlacer();
        case Placer::Zero:       return new ogdf::ZeroPlacer();
        default:                 return new ogdf::BarycenterPlacer();
    }
}

// Convert our Merger enum to OGDF MultilevelBuilder
ogdf::MultilevelBuilder* create_merger(Merger m, double factor, int adjustment) {
    ogdf::MultilevelBuilder* merger = nullptr;
    switch (m) {
        case Merger::EdgeCover: {
            auto* ecm = new ogdf::EdgeCoverMerger();
            ecm->setFactor(factor);
            ecm->setEdgeLengthAdjustment(adjustment);
            merger = ecm;
            break;
        }
        case Merger::LocalBiconnected: {
            auto* lbm = new ogdf::LocalBiconnectedMerger();
            lbm->setFactor(factor);
            lbm->setEdgeLengthAdjustment(adjustment);
            merger = lbm;
            break;
        }
        case Merger::Solar: {
            merger = new ogdf::SolarMerger();
            break;
        }
        case Merger::IndependentSet: {
            auto* ism = new ogdf::IndependentSetMerger();
            ism->setSearchDepthBase(factor);
            merger = ism;
            break;
        }
        default: {
            auto* lbm = new ogdf::LocalBiconnectedMerger();
            lbm->setFactor(factor);
            lbm->setEdgeLengthAdjustment(adjustment);
            merger = lbm;
            break;
        }
    }
    return merger;
}

// Convert our ScalingType to OGDF
ogdf::ScalingLayout::ScalingType to_ogdf_scaling(ScalingType st) {
    switch (st) {
        case ScalingType::Absolute:
            return ogdf::ScalingLayout::ScalingType::Absolute;
        case ScalingType::RelativeToAvgLength:
            return ogdf::ScalingLayout::ScalingType::RelativeToAvgLength;
        case ScalingType::RelativeToDesiredLength:
            return ogdf::ScalingLayout::ScalingType::RelativeToDesiredLength;
        case ScalingType::RelativeToDrawing:
        default:
            return ogdf::ScalingLayout::ScalingType::RelativeToDrawing;
    }
}

// Per-level adaptive force layout. This is the major new addition to the layout
// in TMAP version 2.
//
// Drives the multilevel loop manually (mirroring ModularMultilevelMixer) and
// sets the FME node size on EVERY level from that level's node count, via the law
// nodeSize(n) = min(ns_cap, ns_coef / n^ns_exp). Coarse levels (few nodes) get
// larger repulsion so the global skeleton spreads and fills; the finest level
// stays small so no lattice/grid artifact forms. The coarsest level is seeded on
// a disc and each level's frame is randomly rotated (quad_rotate) to keep the
// multipole's 4-fold anisotropy from locking to fixed axes (no central cross, except in
// extreme cases).
class PerLevelAdaptiveLayout : public ogdf::LayoutModule {
public:
    PerLevelAdaptiveLayout(const LayoutConfig& cfg, unsigned threads, std::mt19937& rng)
        : cfg_(cfg), threads_(threads), rng_(rng) {}

    void call(ogdf::GraphAttributes& GA) override {
        auto* fme = new ogdf::FastMultipoleEmbedder();
        fme->setNumIterations(cfg_.fme_iterations);
        fme->setMultipolePrec(cfg_.fme_precision);
        fme->setDefaultEdgeLength(1);
        fme->setDefaultNodeSize(1);
        fme->setRandomize(false);
        fme->setNumberOfThreads(threads_);

        auto* sl = new ogdf::ScalingLayout();
        sl->setLayoutRepeats(cfg_.sl_repeats);

        // ScalingLayout takes ownership of fme, will later be deleted with it
        sl->setSecondaryLayout(fme);
        sl->setExtraScalingSteps(cfg_.sl_extra_scaling_steps);
        sl->setScalingType(to_ogdf_scaling(cfg_.sl_scaling_type));
        sl->setScaling(cfg_.sl_scaling_min, cfg_.sl_scaling_max);

        ogdf::MultilevelBuilder* merger =
            create_merger(cfg_.merger, cfg_.merger_factor, cfg_.merger_adjustment);
        ogdf::InitialPlacer* placer = create_placer(cfg_.placer);

        ogdf::MultilevelGraph mlg(GA);
        ogdf::Graph& lg = mlg.getGraph();
        merger->buildAllLevels(mlg);
        seedCoarsestOnDisc(mlg.getGraphAttributes(), lg);

        while (mlg.getLevel() > 0) {
            applyLevelSize(mlg.getGraphAttributes(), lg);
            runScalingLevel(sl, mlg.getGraphAttributes(), lg);
            mlg.moveToZero();
            placer->placeOneLevel(mlg);
        }

        // finest level
        applyLevelSize(mlg.getGraphAttributes(), lg);
        runScalingLevel(sl, mlg.getGraphAttributes(), lg);
        mlg.exportAttributes(GA);

        // also deletes fme (its secondary layout)
        delete sl;
        delete merger;
        delete placer;
    }

private:
    double nodeSizeForLevel(int nLevel) const {
        return std::min(cfg_.ns_cap,
            cfg_.ns_coef / std::pow(static_cast<double>(std::max(1, nLevel)), cfg_.ns_exp));
    }
    void applyLevelSize(ogdf::GraphAttributes& lga, const ogdf::Graph& lg) const {
        const double ns = nodeSizeForLevel(lg.numberOfNodes());
        for (ogdf::node v : lg.nodes) {
            lga.width(v) = lga.height(v) = ns;
        }
    }
    void seedCoarsestOnDisc(ogdf::GraphAttributes& cga, const ogdf::Graph& lg) {
        std::uniform_real_distribution<double> ang(0.0, 6.2831853);
        std::uniform_real_distribution<double> rad(0.0, 1.0);
        for (ogdf::node v : lg.nodes) {
            const double r = std::sqrt(rad(rng_));
            const double a = ang(rng_);
            cga.x(v) = r * std::cos(a);
            cga.y(v) = r * std::sin(a);
        }
    }
    void runScalingLevel(ogdf::ScalingLayout* sl, ogdf::GraphAttributes& lga,
            const ogdf::Graph& lg) {
        if (!cfg_.quad_rotate) {
            sl->call(lga);
            return;
        }
        std::uniform_real_distribution<double> rot(0.0, 6.2831853);
        const double th = rot(rng_), c = std::cos(th), s = std::sin(th);
        for (ogdf::node v : lg.nodes) {
            const double xx = lga.x(v), yy = lga.y(v);
            lga.x(v) = c * xx - s * yy;
            lga.y(v) = s * xx + c * yy;
        }
        sl->call(lga);

        // rotate back so the frame stays consistent
        for (ogdf::node v : lg.nodes) {
            const double xx = lga.x(v), yy = lga.y(v);
            lga.x(v) = c * xx + s * yy;
            lga.y(v) = -s * xx + c * yy;
        }
    }

    const LayoutConfig& cfg_;
    unsigned threads_;
    std::mt19937& rng_;
};

struct RawEdge {
    uint32_t u;
    uint32_t v;
    float w;
};

struct DisjointSet {
    std::vector<uint32_t> parent;
    std::vector<uint32_t> size;

    explicit DisjointSet(uint32_t n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0u);
    }

    uint32_t find(uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    bool unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
        return true;
    }
};

// Bucket-sort + L1-cache-local deduplication of undirected edges (u < v),
// keeping the minimum finite non-negative weight per undirected pair.
// Also outputs the global maximum valid weight across input edges.
template <typename VisitFn>
std::vector<RawEdge> deduplicate_undirected_edges(
    uint32_t vertex_count,
    VisitFn&& visit_valid_edges,
    float& out_max_weight
) {
    out_max_weight = 0.0f;
    std::vector<uint32_t> deg(vertex_count, 0);

    // Pass 1: count canonical undirected occurrences per smaller endpoint u
    visit_valid_edges([&](uint32_t u, uint32_t /*v*/, float w) {
        deg[u] += 1;
        if (w > out_max_weight) out_max_weight = w;
    });

    std::vector<size_t> offset(static_cast<size_t>(vertex_count) + 1, 0);
    for (uint32_t i = 0; i < vertex_count; ++i) {
        offset[i + 1] = offset[i] + deg[i];
    }
    const size_t total = offset[vertex_count];
    if (total == 0) {
        return {};
    }

    // Pass 2: scatter (v, w) into per-u contiguous slices
    std::vector<std::pair<uint32_t, float>> bucket(total);
    std::vector<size_t> cursor(offset.begin(), offset.begin() + vertex_count);
    visit_valid_edges([&](uint32_t u, uint32_t v, float w) {
        bucket[cursor[u]++] = {v, w};
    });

    // Free cursor/deg early
    {
        std::vector<size_t>().swap(cursor);
        std::vector<uint32_t>().swap(deg);
    }

    // Pass 3: sort each tiny per-u slice by v and collapse duplicates keeping min weight
    std::vector<RawEdge> edges;
    edges.reserve(total);
    for (uint32_t u = 0; u < vertex_count; ++u) {
        const size_t b = offset[u];
        const size_t e = offset[u + 1];
        if (b == e) continue;
        if (e - b > 1) {
            std::sort(
                bucket.begin() + static_cast<std::ptrdiff_t>(b),
                bucket.begin() + static_cast<std::ptrdiff_t>(e),
                [](const auto& a, const auto& c) { return a.first < c.first; }
            );
        }
        uint32_t cur_v = bucket[b].first;
        float cur_w = bucket[b].second;
        for (size_t idx = b + 1; idx < e; ++idx) {
            const uint32_t nv = bucket[idx].first;
            const float nw = bucket[idx].second;
            if (nv == cur_v) {
                if (nw < cur_w) cur_w = nw;
            } else {
                edges.push_back({u, cur_v, cur_w});
                cur_v = nv;
                cur_w = nw;
            }
        }
        edges.push_back({u, cur_v, cur_w});
    }
    return edges;
}

// Compute Minimum Spanning Forest directly on flat edges via Kruskal's algorithm.
// Avoids inserting millions of non-MST edges into OGDF's linked-list graph.
std::vector<RawEdge> kruskal_mst(uint32_t vertex_count, std::vector<RawEdge>& edges) {
    if (edges.empty() || vertex_count <= 1) {
        return {};
    }
    std::sort(edges.begin(), edges.end(), [](const RawEdge& a, const RawEdge& b) {
        if (a.w != b.w) return a.w < b.w;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    DisjointSet dsu(vertex_count);
    std::vector<RawEdge> mst;
    const size_t max_mst_edges = static_cast<size_t>(vertex_count) - 1;
    mst.reserve(std::min(edges.size(), max_mst_edges));

    for (const RawEdge& e : edges) {
        if (dsu.unite(e.u, e.v)) {
            mst.push_back(e);
            if (mst.size() == max_mst_edges) {
                break;
            }
        }
    }
    return mst;
}

LayoutResult layout_from_dedup_edges(
    uint32_t vertex_count,
    std::vector<RawEdge> edges,
    float max_weight,
    const LayoutConfig& config,
    bool create_mst
) {
    LayoutResult result;

    if (vertex_count == 0) {
        return result;
    }
    if (vertex_count == 1) {
        result.x = {0.0f};
        result.y = {0.0f};
        return result;
    }

    if (create_mst && !edges.empty()) {
        std::vector<RawEdge> mst = kruskal_mst(vertex_count, edges);
        edges.swap(mst);
        std::vector<RawEdge>().swap(mst);
    }

    if (max_weight <= 0.0f) {
        max_weight = 1.0f;
    }

    // OGDF uses a process-wide random seed, even with the GIL released.
    static std::mutex layout_mutex;
    std::lock_guard<std::mutex> guard(layout_mutex);
    if (config.deterministic) {
        const int seed = static_cast<int>(config.seed.value_or(0u));
        ogdf::setSeed(seed);
    }

    // Build OGDF graph with only the surviving edges (N-1 for MST!)
    ogdf::EdgeWeightedGraph<float> g;
    std::vector<ogdf::node> nodes(vertex_count);
    for (uint32_t i = 0; i < vertex_count; i++) {
        nodes[i] = g.newNode();
    }

    ogdf::EdgeArray<float> orig_weights(g);
    for (const RawEdge& e : edges) {
        ogdf::edge ge = g.newEdge(nodes[e.u], nodes[e.v], e.w / max_weight);
        orig_weights[ge] = e.w;
    }
    // Free flat edge vector before OGDF layout allocations
    std::vector<RawEdge>().swap(edges);

    // Count connected components
    ogdf::NodeArray<int> component(g);
    int n_components = ogdf::connectedComponents(g, component);

    // Create GraphAttributes
    ogdf::GraphAttributes ga(g);
    ga.setAllHeight(config.node_size);
    ga.setAllWidth(config.node_size);

    const unsigned rng_seed = config.seed.has_value()
        ? config.seed.value()
        : (config.deterministic ? 0u : std::random_device{}());
    std::mt19937 rng(rng_seed);
    const unsigned threads = config.deterministic
        ? 1u
        : std::max(1u, std::thread::hardware_concurrency());

    if (config.adaptive) {
        if (n_components > 1) {
            auto* inner = new PerLevelAdaptiveLayout(config, threads, rng);
            auto* csl = new ogdf::ComponentSplitterLayout();
            csl->setPacker(new ogdf::TileToRowsCCPacker());
            csl->setLayoutModule(inner);

            ogdf::PreprocessorLayout ppl;
            ppl.setLayoutModule(csl);
            ppl.setRandomizePositions(false);
            ppl.call(ga);
        } else {
            PerLevelAdaptiveLayout adaptive(config, threads, rng);
            adaptive.call(ga);
        }
    } else {
        ogdf::MultilevelGraph mlg(ga);

        auto* fme = new ogdf::FastMultipoleEmbedder();
        fme->setNumIterations(config.fme_iterations);
        fme->setMultipolePrec(config.fme_precision);
        fme->setDefaultEdgeLength(1);
        fme->setDefaultNodeSize(1);
        fme->setRandomize(false);
        if (config.deterministic) {
            fme->setNumberOfThreads(1);
        }

        auto* sl = new ogdf::ScalingLayout();
        sl->setLayoutRepeats(config.sl_repeats);
        sl->setSecondaryLayout(fme);
        sl->setExtraScalingSteps(config.sl_extra_scaling_steps);
        sl->setScalingType(to_ogdf_scaling(config.sl_scaling_type));
        sl->setScaling(config.sl_scaling_min, config.sl_scaling_max);

        ogdf::InitialPlacer* placer = create_placer(config.placer);
        ogdf::MultilevelBuilder* merger = create_merger(
            config.merger, config.merger_factor, config.merger_adjustment);

        auto* mmm = new ogdf::ModularMultilevelMixer();
        mmm->setLayoutRepeats(config.mmm_repeats);
        mmm->setLevelLayoutModule(sl);
        mmm->setInitialPlacer(placer);
        mmm->setMultilevelBuilder(merger);

        if (n_components > 1) {
            auto* csl = new ogdf::ComponentSplitterLayout();
            auto* packer = new ogdf::TileToRowsCCPacker();
            csl->setPacker(packer);
            csl->setLayoutModule(mmm);

            ogdf::PreprocessorLayout ppl;
            ppl.setLayoutModule(csl);
            ppl.setRandomizePositions(false);
            ppl.call(mlg);
        } else {
            mmm->call(mlg);
        }
        mlg.exportAttributes(ga);
    }

    if (config.untangle) {
        UntangleParams up;
        up.rotate = (config.untangle_mode == UntangleMode::Rotate);
        up.max_sub = config.untangle_max_sub;
        up.passes = config.untangle_passes;
        up.rot_steps = config.untangle_rot_steps;
        up.max_angle = config.untangle_max_angle * 3.14159265358979323846 / 180.0;
        up.slide_eps = config.untangle_slide_eps;
        up.slide_steps = config.untangle_slide_steps;
        untangle_post_pass(g, ga, up, rng);
    }

    result.x.resize(vertex_count);
    result.y.resize(vertex_count);

    int i = 0;
    for (ogdf::node v : g.nodes) {
        result.x[i] = static_cast<float>(ga.x(v));
        result.y[i] = static_cast<float>(ga.y(v));
        i++;
    }

    if (!result.x.empty()) {
        float min_x = *std::min_element(result.x.begin(), result.x.end());
        float max_x = *std::max_element(result.x.begin(), result.x.end());
        float min_y = *std::min_element(result.y.begin(), result.y.end());
        float max_y = *std::max_element(result.y.begin(), result.y.end());

        float diff_x = max_x - min_x;
        float diff_y = max_y - min_y;

        if (diff_x < 1e-10f) diff_x = 1.0f;
        if (diff_y < 1e-10f) diff_y = 1.0f;

        for (size_t j = 0; j < result.x.size(); j++) {
            result.x[j] = (result.x[j] - min_x) / diff_x - 0.5f;
            result.y[j] = (result.y[j] - min_y) / diff_y - 0.5f;
        }
    }

    const size_t n_out_edges = static_cast<size_t>(g.numberOfEdges());
    result.s.reserve(n_out_edges);
    result.t.reserve(n_out_edges);
    result.w.reserve(n_out_edges);
    for (ogdf::edge e : g.edges) {
        result.s.push_back(static_cast<uint32_t>(e->source()->index()));
        result.t.push_back(static_cast<uint32_t>(e->target()->index()));
        result.w.push_back(orig_weights[e]);
    }

    return result;
}

}  // namespace

LayoutResult layout_from_edge_list(
    uint32_t vertex_count,
    const std::vector<std::tuple<uint32_t, uint32_t, float>>& edges,
    const LayoutConfig& config,
    bool create_mst
) {
    if (vertex_count == 0) {
        return LayoutResult{};
    }
    if (vertex_count == 1) {
        LayoutResult r;
        r.x = {0.0f};
        r.y = {0.0f};
        return r;
    }

    float max_weight = 0.0f;
    auto dedup = deduplicate_undirected_edges(
        vertex_count,
        [&](auto&& emit) {
            for (const auto& [src, tgt, w] : edges) {
                if (w >= 0.0f && std::isfinite(w) && src < vertex_count && tgt < vertex_count &&
                    src != tgt) {
                    const uint32_t u = (src < tgt) ? src : tgt;
                    const uint32_t v = (src < tgt) ? tgt : src;
                    emit(u, v, w);
                }
            }
        },
        max_weight
    );

    return layout_from_dedup_edges(vertex_count, std::move(dedup), max_weight, config, create_mst);
}

LayoutResult layout_from_knn_arrays(
    uint32_t vertex_count,
    const int32_t* indices,
    const float* distances,
    size_t k,
    const LayoutConfig& config,
    bool create_mst
) {
    if (vertex_count == 0) {
        return LayoutResult{};
    }
    if (vertex_count == 1) {
        LayoutResult r;
        r.x = {0.0f};
        r.y = {0.0f};
        return r;
    }

    float max_weight = 0.0f;
    auto dedup = deduplicate_undirected_edges(
        vertex_count,
        [&](auto&& emit) {
            for (uint32_t i = 0; i < vertex_count; ++i) {
                const size_t row = static_cast<size_t>(i) * k;
                for (size_t j_idx = 0; j_idx < k; ++j_idx) {
                    const int32_t j_raw = indices[row + j_idx];
                    if (j_raw < 0) continue;
                    const uint32_t j = static_cast<uint32_t>(j_raw);
                    if (j >= vertex_count || j == i) continue;
                    const float w = distances[row + j_idx];
                    if (w >= 0.0f && std::isfinite(w)) {
                        const uint32_t u = (i < j) ? i : j;
                        const uint32_t v = (i < j) ? j : i;
                        emit(u, v, w);
                    }
                }
            }
        },
        max_weight
    );

    return layout_from_dedup_edges(vertex_count, std::move(dedup), max_weight, config, create_mst);
}
}

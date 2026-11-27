// Opt-in, exact subgraph fusions. Match before allocation to keep operands
// alive, and again at dispatch to verify the actual buffer ranges.
struct vk_experimental_constants {
    uint32_t value[24] {};
    uint32_t offset[8] {};
};
static_assert(sizeof(vk_experimental_constants) == 128);

struct vk_experimental_plan {
    const char * label = nullptr;
    vk_pipeline pipeline;
    std::array<vk_pipeline, 2> next_pipelines {};
    std::array<std::array<uint32_t, 3>, 2> next_groups {};
    uint32_t scratch_floats = 0;
    std::vector<const ggml_tensor *> members;
    std::array<const ggml_tensor *, 7> inputs {};
    ggml_tensor * output = nullptr;
    bool exact_alias = false;
    const ggml_tensor * state_store = nullptr;
    int state_store_index = -1;
    vk_experimental_constants pc;
    std::array<uint32_t, 3> groups {1, 1, 1};
};

static bool vk_exp_f32(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && !ggml_is_empty(t) &&
        ggml_nbytes(t) <= UINT32_MAX && ggml_is_contiguous(t);
}

static bool vk_exp_op(const ggml_tensor * t, ggml_op op) {
    return t && t->op == op;
}

static uint32_t vk_exp_float(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static bool vk_exp_scale(const ggml_tensor * t) {
    return vk_exp_op(t, GGML_OP_SCALE) && ggml_get_op_params_f32(t, 1) == 0.0f &&
        std::isfinite(ggml_get_op_params_f32(t, 0));
}

static bool vk_exp_unary(const ggml_tensor * t, ggml_unary_op op) {
    return vk_exp_op(t, GGML_OP_UNARY) && ggml_get_unary_op(t) == op;
}

static bool vk_exp_l2_clip(const ggml_cgraph * graph, int end, ggml_tensor * out, vk_experimental_plan & p) {
    if (!vk_exp_scale(out) || !vk_exp_f32(out)) {
        return false;
    }
    const auto * norm = out->src[0];
    if (!vk_exp_op(norm, GGML_OP_L2_NORM) || !vk_exp_f32(norm) || !ggml_are_same_shape(norm, out)) {
        return false;
    }
    const auto * x = norm->src[0];
    const float threshold = ggml_get_op_params_f32(out, 0);
    if (!std::isfinite(threshold) || threshold <= 0 || ggml_get_op_params_f32(norm, 0) != threshold ||
        !vk_exp_f32(x) || !ggml_are_same_shape(x, norm) || x->ne[0] > 4096) {
        return false;
    }
    p.members = {norm, out};
    p.inputs[0] = x;
    if (x->op == GGML_OP_MUL && vk_exp_f32(x->src[0]) && vk_exp_f32(x->src[1]) &&
        ggml_are_same_shape(x->src[0], x) && x->src[1]->ne[0] == x->ne[0] &&
        (x->src[1]->ne[1] == 1 || x->src[1]->ne[1] == x->ne[1]) &&
        x->src[1]->ne[2] == 1 && x->src[1]->ne[3] == 1) {
        for (int i = std::max(0, end - 40); i < end; ++i) {
            if (graph->nodes[i] == x && ggml_node_get_use_count(graph, i) == 1) {
                p.members.push_back(x);
                p.inputs[0] = x->src[0];
                p.inputs[1] = x->src[1];
                p.pc.value[3] = ggml_nelements(x->src[1]);
                break;
            }
        }
    }
    p.pc.value[0] = x->ne[0];
    p.pc.value[1] = vk_exp_float(threshold);
    p.groups[0] = ggml_nrows(x);
    p.exact_alias = true;
    p.label = "L2_CLIP";
    return true;
}

// Match two independent F32 projections of the same short vector, then
// tanh and the exact residual gate. Only single-token contiguous data.
static bool vk_exp_controller(ggml_backend_vk_context * ctx, ggml_tensor * out, vk_experimental_plan & p) {
    if (!vk_exp_op(out, GGML_OP_ADD) || !vk_exp_f32(out) || !ggml_is_vector(out)) {
        return false;
    }
    const auto * sub = out->src[0];
    const auto * mul_gain = out->src[1];
    if (!vk_exp_op(sub, GGML_OP_SUB) || !vk_exp_op(mul_gain, GGML_OP_MUL)) {
        return false;
    }
    const auto * cur = sub->src[0];
    const auto * mul_forget = sub->src[1];
    if (!vk_exp_op(mul_forget, GGML_OP_MUL) || mul_forget->src[1] != cur) {
        return false;
    }
    const auto * msg = mul_gain->src[1];
    const auto * gain = mul_gain->src[0];
    const auto * forget = mul_forget->src[0];
    if (!vk_exp_unary(gain, GGML_UNARY_OP_TANH) || !vk_exp_unary(forget, GGML_UNARY_OP_TANH)) {
        return false;
    }
    const auto * gain_mm = gain->src[0];
    const auto * forget_mm = forget->src[0];
    if (!vk_exp_op(gain_mm, GGML_OP_MUL_MAT) || !vk_exp_op(forget_mm, GGML_OP_MUL_MAT) ||
        gain_mm->src[1] != forget_mm->src[1]) {
        return false;
    }
    for (const auto * t : {cur, msg, sub, mul_gain, mul_forget, gain, forget, gain_mm, forget_mm}) {
        if (!vk_exp_f32(t) || !ggml_are_same_shape(t, out)) {
            return false;
        }
    }
    const auto * gate = gain_mm->src[1];
    const auto * gain_w = gain_mm->src[0];
    const auto * forget_w = forget_mm->src[0];
    if (!vk_exp_f32(gate) || !ggml_is_vector(gate) || gate->ne[0] > 128) {
        return false;
    }
    for (const auto * w : {gain_w, forget_w}) {
        if (!vk_exp_f32(w) || w->ne[0] != gate->ne[0] || w->ne[1] != out->ne[0] ||
            w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    }
    for (const auto * t : {gain_mm, forget_mm}) {
        if (ggml_prec_get_acc(t) != GGML_PREC_UNDEFINED ||
            ggml_prec_get_src(t, 0) != GGML_PREC_UNDEFINED || ggml_prec_get_src(t, 1) != GGML_PREC_UNDEFINED) {
            return false;
        }
    }
    p.members = {gain_mm, forget_mm, gain, forget, mul_forget, sub, mul_gain, out};
    p.inputs[0] = cur;
    p.inputs[1] = msg;
    p.inputs[2] = gain_w;
    p.inputs[3] = forget_w;
    p.inputs[4] = gate;
    p.pc.value[0] = out->ne[0];
    p.pc.value[1] = gate->ne[0];
    const uint32_t rows = 128 / ctx->device->controller_lanes;
    p.groups[0] = (out->ne[0] + rows - 1) / rows;
    p.label = "CONTROLLER_GATE";
    p.pipeline = ctx->device->pipeline_controller_gate;
    return true;
}

static bool vk_exp_short_conv(ggml_tensor * out, vk_experimental_plan & p) {
    if (!vk_exp_scale(out) || !vk_exp_f32(out) || !ggml_is_vector(out) ||
        !vk_exp_op(out->src[0], GGML_OP_ADD)) {
        return false;
    }
    const auto * add = out->src[0];
    const auto * res = add->src[0];
    if (!vk_exp_f32(res) || !ggml_are_same_shape(res, out)) {
        return false;
    }
    const auto * reshape = add->src[1];
    std::vector<const ggml_tensor *> dynamic_adds;
    while (vk_exp_op(reshape, GGML_OP_ADD) && dynamic_adds.size() < 4) {
        dynamic_adds.push_back(reshape);
        reshape = reshape->src[0];
    }
    if (!vk_exp_op(reshape, GGML_OP_RESHAPE) || !vk_exp_op(reshape->src[0], GGML_OP_SSM_CONV) ||
        !ggml_are_same_shape(reshape, out)) {
        return false;
    }
    const auto * conv = reshape->src[0];
    const auto * x = conv->src[0];
    const auto * w = conv->src[1];
    if (!vk_exp_f32(x) || !vk_exp_f32(w) || !vk_exp_f32(conv) ||
        w->ne[0] < 2 || w->ne[0] > 8 || x->ne[0] != w->ne[0] || x->ne[1] != w->ne[1] ||
        x->ne[2] != 1 || x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        out->ne[0] != x->ne[1] || !ggml_are_same_shape(conv, reshape)) {
        return false;
    }
    const int taps = w->ne[0];
    std::vector<const ggml_tensor *> members {conv, reshape, add, out};
    const ggml_tensor * dynamic = nullptr;
    if (!dynamic_adds.empty()) {
        if ((int) dynamic_adds.size() != taps) {
            return false;
        }
        std::reverse(dynamic_adds.begin(), dynamic_adds.end());
        for (int lag = 0; lag < taps; ++lag) {
            const auto * sum = dynamic_adds[lag];
            const auto * term = sum->src[1];
            if (!vk_exp_op(term, GGML_OP_RESHAPE) || !ggml_are_same_shape(term, out) ||
                !vk_exp_op(term->src[0], GGML_OP_MUL)) {
                return false;
            }
            const auto * mul = term->src[0];
            const auto * window = mul->src[0];
            const auto * tap = mul->src[1];
            if (!vk_exp_op(window, GGML_OP_RESHAPE) || !vk_exp_op(window->src[0], GGML_OP_CONT) ||
                !vk_exp_op(tap, GGML_OP_VIEW)) {
                return false;
            }
            const auto * cont = window->src[0];
            if (!vk_exp_op(cont->src[0], GGML_OP_TRANSPOSE) || !vk_exp_op(cont->src[0]->src[0], GGML_OP_VIEW)) {
                return false;
            }
            const auto * past = cont->src[0]->src[0];
            const auto * coeff = tap->src[0];
            if (!vk_exp_f32(coeff) || (dynamic && dynamic != coeff) ||
                coeff->ne[0] != taps || coeff->ne[2] != 1 || coeff->ne[3] != 1 ||
                out->ne[0] % coeff->ne[1] != 0 ||
                tap->view_offs != coeff->view_offs + lag*sizeof(float) ||
                tap->ne[0] != 1 || tap->ne[1] != coeff->ne[1] || tap->ne[2] != 1 || tap->ne[3] != 1 ||
                tap->nb[1] != coeff->nb[1] || past->src[0] != x ||
                past->view_offs != (taps - 1 - lag)*sizeof(float) ||
                past->ne[0] != 1 || past->ne[1] != out->ne[0] || past->ne[2] != 1 || past->ne[3] != 1 ||
                past->nb[1] != x->nb[1] || window->ne[0] != out->ne[0]/coeff->ne[1] ||
                window->ne[1] != coeff->ne[1] || window->ne[2] != 1 || window->ne[3] != 1 ||
                !ggml_are_same_shape(window, mul)) {
                return false;
            }
            dynamic = coeff;
            members.insert(members.end(), {cont, window, mul, term, sum});
        }
    }
    p.members = std::move(members);
    p.inputs[0] = x;
    p.inputs[1] = w;
    p.inputs[2] = res;
    p.inputs[3] = dynamic;
    p.pc.value[0] = out->ne[0];
    p.pc.value[1] = vk_exp_float(ggml_get_op_params_f32(out, 0));
    p.pc.value[2] = taps;
    p.pc.value[3] = dynamic ? out->ne[0]/dynamic->ne[1] : 0;
    p.groups[0] = (out->ne[0] + 63) / 64;
    p.exact_alias = true;
    p.label = "SHORT_CONV";
    return true;
}

// The ordinary single-token state store copies the last taps-1 samples
// from CONCAT into a disjoint, preallocated recurrent-state cell.
static bool vk_exp_short_conv_history(ggml_backend_vk_context * ctx, const ggml_cgraph * graph,
                                     int end, vk_experimental_plan & p) {
    const auto * cat = p.inputs[0];
    const auto * cur = p.inputs[2];
    const int64_t width = p.pc.value[2] - 1;
    const int64_t channels = p.pc.value[0];
    if (!vk_exp_op(cat, GGML_OP_CONCAT) || ggml_get_op_params_i32(cat, 0) != 0) {
        return false;
    }
    const auto * history = cat->src[0];
    const auto * tail = cat->src[1];
    if (!vk_exp_f32(history) || history->ne[0] != width || history->ne[1] != channels ||
        history->ne[2] != 1 || history->ne[3] != 1 || !vk_exp_op(tail, GGML_OP_TRANSPOSE) ||
        !vk_exp_op(tail->src[0], GGML_OP_RESHAPE) || tail->src[0]->src[0] != cur ||
        tail->ne[0] != 1 || tail->ne[1] != channels || tail->ne[2] != 1 || tail->ne[3] != 1 ||
        tail->nb[1] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * store = nullptr;
    for (int i = end - 1; i >= std::max(0, end - 64); --i) {
        const auto * node = graph->nodes[i];
        if (!vk_exp_op(node, GGML_OP_CPY) || !vk_exp_op(node->src[0], GGML_OP_VIEW) ||
            node->src[0]->src[0] != cat) {
            continue;
        }
        if (store || ggml_node_get_use_count(graph, i) != 0) {
            return false;
        }
        store = node;
    }
    if (!store) {
        return false;
    }
    const auto * source = store->src[0];
    const auto * dest = store->src[1];
    if (source->type != GGML_TYPE_F32 || source->view_src != cat || source->view_offs != sizeof(float) ||
        source->ne[0] != width || source->ne[1] != channels || source->ne[2] != 1 || source->ne[3] != 1 ||
        source->nb[0] != sizeof(float) || source->nb[1] != cat->nb[1] ||
        !vk_exp_op(dest, GGML_OP_VIEW) || !vk_exp_f32(dest) || dest->ne[0] != width*channels ||
        !ggml_is_vector(dest) || !vk_exp_op(dest->view_src, GGML_OP_NONE) ||
        store->view_src != dest->view_src || store->view_offs != dest->view_offs) {
        return false;
    }

    const bool split = ctx->device->short_conv_history_mode == 1;
    const auto & pipeline = split ? ctx->device->pipeline_short_conv_history_result :
                                    ctx->device->pipeline_short_conv_history_fused;
    if (!pipeline || (split && !ctx->device->pipeline_short_conv_history_store)) {
        return false;
    }
    std::vector<const ggml_tensor *> views;
    for (const auto * member : p.members) {
        if (member->op == GGML_OP_CONT) {
            const auto * transpose = member->src[0];
            views.push_back(transpose);
            views.push_back(transpose->src[0]);
        }
    }
    p.members.insert(p.members.end(), views.begin(), views.end());
    p.members.insert(p.members.end(), {cat, source, store});
    p.inputs[0] = history;
    p.inputs[4] = dest;
    p.state_store = store;
    p.exact_alias = false;
    p.pipeline = pipeline;
    p.label = split ? "SHORT_CONV_HISTORY_SPLIT" : "SHORT_CONV_HISTORY_FUSED";
    return true;
}

static bool vk_exp_situ(ggml_tensor * out, vk_experimental_plan & p) {
    if (out->op != GGML_OP_MUL || !vk_exp_f32(out)) {
        return false;
    }
    const auto * act = out->src[0];
    const auto * up = out->src[1];
    if (!vk_exp_op(act, GGML_OP_MUL) || !vk_exp_scale(up) ||
        !vk_exp_unary(up->src[0], GGML_UNARY_OP_TANH) ||
        !vk_exp_scale(up->src[0]->src[0])) {
        return false;
    }
    const auto * gate = act->src[0];
    const auto * sigmoid = act->src[1];
    if (!vk_exp_scale(gate) || !vk_exp_unary(sigmoid, GGML_UNARY_OP_SIGMOID) ||
        !vk_exp_unary(gate->src[0], GGML_UNARY_OP_TANH) ||
        !vk_exp_scale(gate->src[0]->src[0])) {
        return false;
    }
    const auto * g0 = gate->src[0]->src[0];
    const auto * u0 = up->src[0]->src[0];
    const auto * g = g0->src[0];
    const auto * u = u0->src[0];
    if (sigmoid->src[0] != g) {
        return false;
    }
    for (const auto * t : {g, u}) {
        if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) ||
            ggml_nbytes(t) > UINT32_MAX || !ggml_are_same_shape(t, out)) {
            return false;
        }
        for (int j = 1; j < 4; ++j) {
            if (t->nb[j] % sizeof(float) != 0 || t->nb[j] > UINT32_MAX) {
                return false;
            }
        }
    }
    p.members = {g0, gate->src[0], gate, sigmoid, act, u0, up->src[0], up, out};
    for (const auto * t : p.members) {
        if (!vk_exp_f32(t) || !ggml_are_same_shape(t, out)) {
            return false;
        }
    }
    p.inputs[0] = g;
    p.inputs[1] = u;
    p.pc.value[0] = ggml_nelements(out);
    p.pc.value[1] = out->ne[0];
    p.pc.value[2] = out->ne[1];
    p.pc.value[3] = out->ne[2];
    for (int j = 1; j < 4; ++j) {
        p.pc.value[3 + j] = g->nb[j] / sizeof(float);
        p.pc.value[6 + j] = u->nb[j] / sizeof(float);
    }
    p.pc.value[10] = vk_exp_float(ggml_get_op_params_f32(g0, 0));
    p.pc.value[11] = vk_exp_float(ggml_get_op_params_f32(gate, 0));
    p.pc.value[12] = vk_exp_float(ggml_get_op_params_f32(u0, 0));
    p.pc.value[13] = vk_exp_float(ggml_get_op_params_f32(up, 0));
    p.groups[0] = (ggml_nelements(out) + 63) / 64;
    p.exact_alias = true;
    p.label = "SITU";
    return true;
}

static bool vk_exp_permute(const ggml_tensor * t, int a, int b, int c, int d) {
    return vk_exp_op(t, GGML_OP_PERMUTE) && ggml_get_op_params_i32(t, 0) == a &&
        ggml_get_op_params_i32(t, 1) == b && ggml_get_op_params_i32(t, 2) == c &&
        ggml_get_op_params_i32(t, 3) == d;
}

static bool vk_exp_rel_bias(ggml_tensor * out, vk_experimental_plan & p) {
    if (out->op != GGML_OP_CONT || !vk_exp_f32(out) || !vk_exp_permute(out->src[0], 2, 0, 1, 3)) {
        return false;
    }
    const auto * permute = out->src[0];
    const auto * reshape = permute->src[0];
    if (!vk_exp_op(reshape, GGML_OP_RESHAPE) || !vk_exp_op(reshape->src[0], GGML_OP_GET_ROWS)) {
        return false;
    }
    const auto * gather = reshape->src[0];
    const auto * table = gather->src[0];
    const auto * ids = gather->src[1];
    if (!vk_exp_op(table, GGML_OP_CONT) || !vk_exp_permute(table->src[0], 1, 0, 2, 3) ||
        !vk_exp_op(table->src[0]->src[0], GGML_OP_SUB) ||
        !ids || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ggml_nbytes(ids) > UINT32_MAX) {
        return false;
    }
    const auto * permute0 = table->src[0];
    const auto * sub = permute0->src[0];
    const auto * scores = sub->src[0];
    const auto * sinks = sub->src[1];
    if (!vk_exp_f32(scores) || !vk_exp_f32(sinks) || !ggml_are_same_shape(scores, sub) ||
        scores->ne[3] != 1 || sinks->ne[0] != 1 || sinks->ne[1] != scores->ne[1] ||
        sinks->ne[2] != scores->ne[2] || sinks->ne[3] != 1 ||
        ids->ne[1] != scores->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        reshape->ne[0] != scores->ne[1] || reshape->ne[1] != ids->ne[0] ||
        reshape->ne[2] * reshape->ne[3] != ids->ne[1]) {
        return false;
    }
    p.members = {sub, permute0, table, gather, reshape, permute, out};
    p.inputs[0] = scores;
    p.inputs[1] = sinks;
    p.inputs[2] = ids;
    p.pc.value[0] = scores->ne[0];
    p.pc.value[1] = scores->ne[1];
    p.pc.value[2] = ids->ne[0];
    p.pc.value[3] = reshape->ne[2];
    p.pc.value[4] = ggml_nelements(out);
    p.groups[0] = (ggml_nelements(out) + 63) / 64;
    p.label = "REL_BIAS";
    return true;
}

static bool vk_exp_default_matmul_precision(const ggml_tensor * t) {
    return ggml_prec_get_acc(t) == GGML_PREC_UNDEFINED &&
           ggml_prec_get_src(t, 0) == GGML_PREC_UNDEFINED &&
           ggml_prec_get_src(t, 1) == GGML_PREC_UNDEFINED;
}

static bool vk_exp_depth_mix(ggml_backend_vk_context * ctx, ggml_tensor * out, vk_experimental_plan & p) {
    if (!vk_exp_op(out, GGML_OP_MUL_MAT) || !vk_exp_f32(out) || !vk_exp_default_matmul_precision(out) ||
        out->ne[2] != 1 || out->ne[3] != 1) {
        return false;
    }
    const auto * sm = out->src[0];
    const auto * copy = out->src[1];
    if (!vk_exp_op(sm, GGML_OP_SOFT_MAX) || !vk_exp_f32(sm) || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || !vk_exp_op(copy, GGML_OP_CONT) ||
        !vk_exp_f32(copy) || !vk_exp_op(copy->src[0], GGML_OP_TRANSPOSE)) {
        return false;
    }
    const auto * trans = copy->src[0];
    const auto * scores = sm->src[0];
    const auto * states = trans->src[0];
    if (!vk_exp_op(scores, GGML_OP_MUL_MAT) || !vk_exp_f32(scores) || !vk_exp_default_matmul_precision(scores) ||
        scores->src[0] != states || !vk_exp_op(states, GGML_OP_CONCAT) || !vk_exp_f32(states) ||
        ggml_get_op_params_i32(states, 0) != 1) {
        return false;
    }
    const auto * stack = states->src[0];
    const auto * cur = states->src[1];
    const auto * query = scores->src[1];
    const auto width = states->ne[0];
    const auto rows = states->ne[1];
    if (!vk_exp_f32(stack) || !vk_exp_f32(cur) || !vk_exp_f32(query) || !vk_exp_op(cur, GGML_OP_RMS_NORM) ||
        width > 4096 || rows < 2 || rows > 16 || states->ne[2] != 1 || states->ne[3] != 1 ||
        stack->ne[0] != width || stack->ne[1] != rows - 1 || !ggml_is_matrix(stack) ||
        cur->ne[0] != width || !ggml_is_vector(cur) || query->ne[0] != width ||
        !ggml_is_matrix(query) || query->ne[1] > 4 ||
        scores->ne[0] != rows || scores->ne[1] != query->ne[1] || !ggml_are_same_shape(sm, scores) ||
        copy->ne[0] != rows || copy->ne[1] != width || out->ne[0] != query->ne[1] || out->ne[1] != width) {
        return false;
    }

    const float scale = ggml_get_op_params_f32(sm, 0);
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return false;
    }
    const uint32_t q = query->ne[1];
    const uint32_t tiles = (width + 255) / 256;
    p.members = {states, scores, sm, trans, copy, out};
    p.inputs[0] = stack;
    p.inputs[1] = cur;
    p.inputs[2] = query;
    p.pc.value[0] = width;
    p.pc.value[1] = rows;
    p.pc.value[2] = q;
    p.pc.value[3] = tiles;
    p.pc.value[4] = vk_exp_float(scale);
    const auto & device = ctx->device;
    if (device->depth_mix_mode == 3) {
        p.pipeline = device->pipeline_inkling_depth_tiles;
        p.groups = {tiles, uint32_t(rows), q};
        p.next_pipelines = {device->pipeline_inkling_depth_softmax, device->pipeline_inkling_depth_apply};
        p.next_groups[0] = {q, 1, 1};
        p.next_groups[1] = {tiles, q, 1};
        p.scratch_floats = q * rows * (tiles + 1);
        p.label = "INKLING_DEPTH_V3";
    } else {
        p.pipeline = device->pipeline_inkling_depth_single;
        p.groups = {q, 1, 1};
        p.label = "INKLING_DEPTH_SINGLE";
    }
    return true;
}

static bool vk_exp_controller_down(ggml_backend_vk_context * ctx, ggml_tensor * out, vk_experimental_plan & p) {
    if (!vk_exp_op(out, GGML_OP_MUL_MAT) || !vk_exp_f32(out) || !ggml_is_vector(out) ||
        !vk_exp_default_matmul_precision(out) || out->ne[0] > 256) {
        return false;
    }
    const auto * weight = out->src[0];
    const auto * flat = out->src[1];
    if (!vk_exp_f32(weight) || !ggml_is_matrix(weight) || !vk_exp_op(flat, GGML_OP_RESHAPE) ||
        !vk_exp_f32(flat) || !ggml_is_vector(flat) || weight->ne[1] != out->ne[0]) {
        return false;
    }
    const auto * norm = flat->src[0];
    if (!vk_exp_op(norm, GGML_OP_RMS_NORM) || !vk_exp_f32(norm) ||
        !ggml_is_matrix(norm) || norm->ne[1] != 2 || norm->ne[0] > 4096) {
        return false;
    }
    const auto * cat = norm->src[0];
    if (!vk_exp_op(cat, GGML_OP_CONCAT) || !vk_exp_f32(cat) || ggml_get_op_params_i32(cat, 0) != 1 ||
        !ggml_are_same_shape(cat, norm) || flat->ne[0] != 2*norm->ne[0] || weight->ne[0] != flat->ne[0]) {
        return false;
    }
    const auto * a = cat->src[0];
    const auto * b = cat->src[1];
    if (!vk_exp_f32(a) || !vk_exp_f32(b) || !ggml_is_vector(a) ||
        !ggml_are_same_shape(a, b) || a->ne[0] != norm->ne[0]) {
        return false;
    }
    const float eps = ggml_get_op_params_f32(norm, 0);
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return false;
    }
    const uint32_t width = norm->ne[0];
    const uint32_t tiles = (width + 255) / 256;
    p.members = {cat, norm, flat, out};
    p.inputs[0] = a;
    p.inputs[1] = b;
    p.inputs[2] = weight;
    p.pc.value[0] = width;
    p.pc.value[2] = vk_exp_float(eps);
    p.pc.value[4] = tiles;
    p.pipeline = ctx->device->pipeline_controller_down_stats;
    p.groups = {tiles, 1, 1};
    p.next_pipelines[0] = ctx->device->pipeline_controller_down_apply;
    p.next_groups[0] = {uint32_t(out->ne[0]), 1, 1};
    p.scratch_floats = 2*tiles;
    p.label = "INKLING_CONTROLLER_DOWN";
    return true;
}

static bool vk_exp_reorderable_gap(const ggml_tensor * t) {
    if (ggml_op_is_empty(t->op)) {
        return true;
    }
    if (t->view_src) {
        return false;
    }
    switch (t->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CONT:
        case GGML_OP_CONCAT:
        case GGML_OP_RMS_NORM:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_UNARY:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_REPEAT:
        case GGML_OP_GET_ROWS:
        case GGML_OP_FILL:
        case GGML_OP_PAD:
        case GGML_OP_SSM_CONV:
            return true;
        default:
            return false;
    }
}

// Validate exclusive uses and collect the selected nodes in topological order.
// At optimization time, only pure nodes can be moved later across gaps.
static std::map<int, vk_experimental_plan> ggml_vk_experimental_plans(
        ggml_backend_vk_context * ctx, ggml_cgraph * graph, bool reorder) {
    std::map<int, vk_experimental_plan> plans;
#ifdef GGML_VULKAN_CHECK_RESULTS
    return plans;
#endif
    if (ctx->device->disable_fusion ||
        (!ctx->device->enable_l2_clip_fusion && !ctx->device->depth_mix_mode &&
         !ctx->device->enable_controller_down && !ctx->device->enable_controller_fusion &&
         !ctx->device->enable_short_conv_fusion &&
         !ctx->device->enable_situ_fusion &&
         !ctx->device->enable_rel_bias_fusion)) {
        return plans;
    }
    int previous_end = -1;
    for (int end = 0; end < graph->n_nodes; ++end) {
        vk_experimental_plan p;
        p.output = graph->nodes[end];
        if (ctx->device->enable_l2_clip_fusion && vk_exp_l2_clip(graph, end, p.output, p)) {
            p.pipeline = ctx->device->pipeline_l2_clip;
        }
        if (!p.label && ctx->device->depth_mix_mode) {
            vk_exp_depth_mix(ctx, p.output, p);
        }
        if (!p.label && ctx->device->enable_controller_down) {
            vk_exp_controller_down(ctx, p.output, p);
        }
        if (!p.label && ctx->device->enable_controller_fusion) {
            vk_exp_controller(ctx, p.output, p);
        }
        if (!p.label && ctx->device->enable_short_conv_fusion && vk_exp_short_conv(p.output, p)) {
            p.pipeline = ctx->device->pipeline_short_conv;
            if (ctx->device->short_conv_history_mode) {
                vk_exp_short_conv_history(ctx, graph, end, p);
            }
        }
        if (!p.label && ctx->device->enable_situ_fusion && vk_exp_situ(p.output, p)) {
            p.pipeline = ctx->device->pipeline_situ;
        }
        if (!p.label && ctx->device->enable_rel_bias_fusion && vk_exp_rel_bias(p.output, p)) {
            p.pipeline = ctx->device->pipeline_rel_bias;
        }
        if (!p.label || !p.pipeline || p.members.size() > (p.state_store ? 64 : 30) || p.output->view_src) {
            continue;
        }
        std::vector<int> indices;
        std::vector<ggml_op> ops;
        const int low = std::max(previous_end + 1, end - (p.state_store ? 64 : 40));
        int outputs[2] = {end, -1};
        for (int i = low; i <= end; ++i) {
            const auto * t = graph->nodes[i];
            if (std::find(p.members.begin(), p.members.end(), t) != p.members.end()) {
                indices.push_back(i);
                ops.push_back(t->op);
                if (t == p.state_store) {
                    outputs[1] = i;
                }
            }
        }
        if (indices.size() != p.members.size()) {
            continue;
        }
        if (!ggml_can_fuse_subgraph_ext(graph, indices.data(), indices.size(), ops.data(), outputs, p.state_store ? 2 : 1)) {
            continue;
        }
        const int start = indices.front();
        if (!reorder && end - start + 1 != (int) indices.size()) {
            continue;
        }
        bool safe = true;
        for (int i = start; i <= end; ++i) {
            const auto * t = graph->nodes[i];
            const bool member = std::find(p.members.begin(), p.members.end(), t) != p.members.end();
            // A state-writing fusion cannot move the store past another dispatch.
            if ((t != p.state_store && t->view_src && !ggml_op_is_empty(t->op)) ||
                (!member && (p.state_store ? !ggml_op_is_empty(t->op) : !vk_exp_reorderable_gap(t)))) {
                safe = false;
            }
        }
        const auto & limits = ctx->device->properties.limits;
        for (int k = 0; k < 3; ++k) {
            safe &= p.groups[k] > 0 && p.groups[k] <= limits.maxComputeWorkGroupCount[k];
        }
        for (size_t stage = 0; stage < p.next_pipelines.size(); ++stage) {
            if (p.next_pipelines[stage]) {
                for (int k = 0; k < 3; ++k) {
                    safe &= p.next_groups[stage][k] > 0 && p.next_groups[stage][k] <= limits.maxComputeWorkGroupCount[k];
                }
            }
        }
        safe &= size_t(p.scratch_floats) * sizeof(float) <= limits.maxStorageBufferRange;
        if (!safe || limits.maxPerStageDescriptorStorageBuffers < 8 || limits.maxDescriptorSetStorageBuffers < 8) {
            continue;
        }

        if (reorder) {
            // Only the two declared outputs can escape the state-writing group.
            // The gap check keeps its store from moving across another dispatch.
            std::stable_partition(graph->nodes + start, graph->nodes + end + 1, [&](const ggml_tensor * t) {
                return std::find(p.members.begin(), p.members.end(), t) == p.members.end();
            });
        } else {
            if (!p.output->buffer || !ggml_backend_buffer_is_vk(p.output->buffer)) {
                continue;
            }
            for (size_t k = 0; k < p.inputs.size() + 1; ++k) {
                const auto * t = k == p.inputs.size() ? p.output : p.inputs[k];
                if (!t) {
                    continue;
                }
                if (!t->buffer || !p.output->buffer ||
                    !ggml_backend_buffer_is_vk(t->buffer) ||
                    ggml_nbytes(t) + get_misalign_bytes(ctx, t) > limits.maxStorageBufferRange) {
                    safe = false;
                    break;
                }
                p.pc.offset[k] = get_misalign_bytes(ctx, t) / sizeof(float);
                if (t != p.output && ggml_vk_tensors_overlap(t, p.output, p.exact_alias && t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, p.output) && ggml_is_contiguous(t))) {
                    safe = false;
                    break;
                }
            }
            if (safe && p.state_store) {
                // The store shader reads the old state through the gathered history.
                // Reject any write range which overlaps a source or the result.
                for (size_t k = 0; k < 4; ++k) {
                    if (p.inputs[k] && ggml_vk_tensors_overlap(p.inputs[k], p.inputs[4], false)) {
                        safe = false;
                    }
                }
                p.state_store_index = outputs[1];
            }
            if (!safe) {
                continue;
            }
        }
        // Recompute the start after moving independent nodes ahead of the group.
        plans.emplace(end + 1 - p.members.size(), std::move(p));
        previous_end = end;
    }
    return plans;
}

static void ggml_vk_dispatch_experimental(ggml_backend_vk_context * ctx, vk_context & subctx,
                                         const vk_experimental_plan & p) {
    vk_pipeline pipeline = p.pipeline;
    std::array<vk_subbuffer, 8> buffers;
    for (size_t k = 0; k < p.inputs.size(); ++k) {
        buffers[k] = ggml_vk_tensor_subbuffer(ctx, p.inputs[k] ? p.inputs[k] : p.inputs[0], true);
    }
    buffers[7] = ggml_vk_tensor_subbuffer(ctx, p.output, true);
    if (p.scratch_floats) {
        const size_t scratch_size = size_t(p.scratch_floats) * sizeof(float);
        if (ctx->prealloc_size_x < scratch_size) {
            ctx->prealloc_size_x = scratch_size;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }
        if (ctx->prealloc_x_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }
        buffers[6] = {ctx->prealloc_x, 0, scratch_size};
    }
    auto dispatch = [&](vk_pipeline stage, std::array<uint32_t, 3> groups) {
        ggml_pipeline_request_descriptor_sets(ctx, stage, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, stage,
            {buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], buffers[6], buffers[7]},
            p.pc, groups);
    };
    if (p.state_store && ctx->device->short_conv_history_mode == 1) {
        dispatch(ctx->device->pipeline_short_conv_history_store, p.groups);
        // Both dispatches read the same old inputs and write disjoint ranges.
    }
    dispatch(pipeline, p.groups);
    for (size_t stage = 0; stage < p.next_pipelines.size(); ++stage) {
        if (p.next_pipelines[stage]) {
            ggml_vk_sync_buffers(ctx, subctx);
            dispatch(p.next_pipelines[stage], p.next_groups[stage]);
        }
    }
    if (p.scratch_floats) {
        ctx->prealloc_x_need_sync = true;
    }
}

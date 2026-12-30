// Apple9 LaneQ-2.6 projection specializations.
#include "laneq_metal_common.h"

using LqExpert = LaneQ2p6Expert;
#define LQ_ANTI 0
constant constexpr uint lq_book[32] = LANEQ2P6_LUT32_INIT;
constant constexpr float lq_coeff[16] = LANEQ2P6_COEFF16_INIT;
#include "laneq_apple9.h"

LQ_W13(laneq2p6_w13_r1, 1, 1, LQ_CONST)
LQ_W13(laneq2p6_w13_r2, 2, 2, LQ_TG)
LQ_W13(laneq2p6_w13_r4, 4, 2, LQ_TG)
LQ_W13(laneq2p6_w13_r8, 8, 1, LQ_TG)
LQ_W2(laneq2p6_w2_r1, 1, 2, LQ_TG)
LQ_W2(laneq2p6_w2_r2, 2, 2, LQ_TG)
LQ_W2(laneq2p6_w2_r4, 4, 2, LQ_TG)
LQ_W2(laneq2p6_w2_r8, 8, 2, LQ_TG)

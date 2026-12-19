#pragma once
#include "gpu.hpp"
namespace push {
struct alignas(128) Datagram {
    W grh[10], payload[10];
};
struct alignas(128) Signal {
    U word;
    W count;
};
struct Cq {
    W *buf, *db;
    W entries;
};
struct Queues {
    Cq rx, tx;
    W *sq, *db;
    W send_blocks, received_slots;
    W peer, local, ctrl_hi;
    Datagram *in;
    W *reply;
    Signal *helper;
};
void start(Device &gpu, Queues q, W n);
} // namespace push

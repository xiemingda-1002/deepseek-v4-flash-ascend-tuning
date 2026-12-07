"""The two exact scratch-reusing layouts exercised by the synthetic canary."""
GROUP, WIDTH, HEADS, DIM, TAIL = 4, 2069, 8, 512, 8275
SHAPE = (GROUP, WIDTH, HEADS, DIM)


def forward(native, send, recv, count, exchange):
    packed = send.flatten(0, 1)
    packed[:TAIL].copy_(native)
    packed[TAIL:].zero_()
    exchange(recv, send)
    tnd = send.view(WIDTH, GROUP, HEADS, DIM)
    tnd[:count].copy_(recv[:, :count].transpose(0, 1))
    return tnd[:count].view(count, GROUP * HEADS, DIM)


def reverse(grouped, send, recv, count, exchange):
    send[:, :count].copy_(grouped.view(count, GROUP, HEADS, DIM).transpose(0, 1))
    send[:, count:].zero_()
    exchange(recv, send)
    return recv.flatten(0, 1)[:TAIL]

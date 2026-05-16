CC      = gcc
CFLAGS  = -Wall -Wextra -O2 -std=c11
LIBS    = -lm
TARGET  = run
SRC     = challenge.c

RV_CC     = riscv64-linux-gnu-gcc
RV_TARGET = run.rv

.PHONY: all riscv clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $^ $(LIBS)

riscv: $(SRC)
	$(RV_CC) $(CFLAGS) -static -o $(RV_TARGET) $^ $(LIBS)

clean:
	rm -f $(TARGET) $(RV_TARGET)

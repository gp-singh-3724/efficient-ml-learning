CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

nn_test: main.c nn.c nn.h model_weights.h test_data.h
	$(CC) $(CFLAGS) -o $@ main.c nn.c -lm

run: nn_test
	./nn_test

clean:
	rm -f nn_test

model_weights.h test_data.h:
	@echo "First export your trained network:  .venv/bin/python practice/p04_inference_in_c/export_weights.py  (from the repo root)"; false

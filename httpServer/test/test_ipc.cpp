#include "../src/ipc/shared_memory.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

void testSharedMemoryCreateOpen() {
  std::cout << "Test: Shared Memory Create/Open... ";

  // Create in one process simulation
  ipc::SharedMemoryManager creator;
  assert(creator.create());
  assert(creator.get() != nullptr);

  // Open in another
  ipc::SharedMemoryManager opener;
  assert(opener.open());
  assert(opener.get() != nullptr);

  // Both should see the same data
  creator.get()->perf_counters.total_requests.store(42);
  assert(opener.get()->perf_counters.total_requests.load() == 42);

  opener.close(false);
  creator.close(true);

  std::cout << "PASSED" << std::endl;
}

void testRingBuffer() {
  std::cout << "Test: Ring Buffer Enqueue/Dequeue... ";

  ipc::SharedMemoryManager shm;
  assert(shm.create());

  // Enqueue some requests
  assert(shm.enqueueTextRequest(1, "hello", 5));
  assert(shm.enqueueTextRequest(2, "world", 5));

  // Check head moved
  assert(shm.get()->head.load() == 2);
  assert(shm.get()->tail.load() == 0);

  // Dequeue
  ipc::ReqSlot req;
  assert(shm.dequeueRequest(0, req));
  assert(req.task_id == 1);
  assert(std::string(req.text_data) == "hello");

  assert(shm.dequeueRequest(0, req));
  assert(req.task_id == 2);
  assert(std::string(req.text_data) == "world");

  // Queue should be empty now
  assert(!shm.dequeueRequest(0, req));

  shm.close(true);

  std::cout << "PASSED" << std::endl;
}

void testResponseSubmission() {
  std::cout << "Test: Response Submission... ";

  ipc::SharedMemoryManager shm;
  assert(shm.create());

  // Submit a response
  ipc::RespSlot resp;
  resp.task_id = 123;
  resp.type = ipc::TaskType::TEXT_PROCESS;
  resp.len = 4;
  strcpy(resp.text_result, "TEST");
  resp.processing_time_ns = 1000;

  shm.submitResponse(0, resp);

  // Wait for it
  ipc::RespSlot received;
  assert(shm.waitForResponse(0, received, 1000));
  assert(received.task_id == 123);
  assert(std::string(received.text_result) == "TEST");

  shm.close(true);

  std::cout << "PASSED" << std::endl;
}

void testSemaphore() {
  std::cout << "Test: Semaphore... ";

  ipc::IPCSemaphore sem;
  assert(sem.create("/test_sem", 0));

  // Semaphore should block with timeout
  auto start = std::chrono::steady_clock::now();
  bool result = sem.wait(100); // 100ms timeout
  auto elapsed = std::chrono::steady_clock::now() - start;

  assert(!result); // Should timeout
  assert(
      std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >=
      90);

  // Post and wait should succeed
  assert(sem.post());
  assert(sem.wait(100));

  sem.close(true);

  std::cout << "PASSED" << std::endl;
}

void testConcurrentAccess() {
  std::cout << "Test: Concurrent Access... ";

  ipc::SharedMemoryManager shm;
  assert(shm.create());

  const int NUM_PRODUCERS = 4;
  const int NUM_ITEMS_PER_PRODUCER = 50;

  std::vector<std::thread> producers;
  std::atomic<int> produced_count{0};

  for (int p = 0; p < NUM_PRODUCERS; ++p) {
    producers.emplace_back([&, p]() {
      for (int i = 0; i < NUM_ITEMS_PER_PRODUCER; ++i) {
        uint64_t id = p * 1000 + i;
        std::string msg = "msg_" + std::to_string(id);
        while (!shm.enqueueTextRequest(id, msg.c_str(), msg.size())) {
          std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        produced_count++;
      }
    });
  }

  // Consumer
  std::atomic<int> consumed_count{0};
  std::thread consumer([&]() {
    while (consumed_count < NUM_PRODUCERS * NUM_ITEMS_PER_PRODUCER) {
      ipc::ReqSlot req;
      if (shm.dequeueRequest(0, req)) {
        consumed_count++;
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(10));
      }
    }
  });

  for (auto &t : producers)
    t.join();
  consumer.join();

  assert(produced_count == NUM_PRODUCERS * NUM_ITEMS_PER_PRODUCER);
  assert(consumed_count == NUM_PRODUCERS * NUM_ITEMS_PER_PRODUCER);

  shm.close(true);

  std::cout << "PASSED" << std::endl;
}

int main() {
  std::cout << "==============================" << std::endl;
  std::cout << "IPC Unit Tests" << std::endl;
  std::cout << "==============================" << std::endl;

  testSharedMemoryCreateOpen();
  testRingBuffer();
  testResponseSubmission();
  testSemaphore();
  testConcurrentAccess();

  std::cout << "==============================" << std::endl;
  std::cout << "All tests PASSED!" << std::endl;
  std::cout << "==============================" << std::endl;

  return 0;
}

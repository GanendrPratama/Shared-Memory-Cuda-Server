#include "AppComponent.hpp"
#include "controller/ProcessController.hpp"
#include "dispatcher/dispatcher.hpp"
#include "ipc/shared_memory.hpp"

#include "oatpp/network/Server.hpp"

#include <csignal>
#include <iostream>
#include <thread>
#include <unistd.h>

// Global shutdown flag
static volatile sig_atomic_t g_shutdown = 0;

void signalHandler(int signum) {
  (void)signum;
  g_shutdown = 1;
}

void runServer() {
  // Initialize shared memory
  ipc::SharedMemoryManager shm_manager;
  if (!shm_manager.create()) {
    std::cerr << "Failed to create shared memory" << std::endl;
    return;
  }

  // Initialize dispatcher
  dispatcher::Dispatcher dispatcher;
  if (!dispatcher.initialize(&shm_manager)) {
    std::cerr << "Failed to initialize dispatcher" << std::endl;
    shm_manager.close(true);
    return;
  }

  // Create Oat++ components
  AppComponent components;

  // Get the router component
  OATPP_COMPONENT(std::shared_ptr<oatpp::web::server::HttpRouter>, router);

  // Create and add controller
  auto controller =
      controller::ProcessController::createShared(&shm_manager, &dispatcher);
  router->addController(controller);

  // Get connection handler and provider
  OATPP_COMPONENT(std::shared_ptr<oatpp::network::ConnectionHandler>,
                  connectionHandler);
  OATPP_COMPONENT(std::shared_ptr<oatpp::network::ServerConnectionProvider>,
                  connectionProvider);

  // Create server
  oatpp::network::Server server(connectionProvider, connectionHandler);

  std::cout << "============================================" << std::endl;
  std::cout << " Shared Memory CUDA Worker Server" << std::endl;
  std::cout << "============================================" << std::endl;
  std::cout << "Server running on http://0.0.0.0:8000" << std::endl;
  std::cout << std::endl;
  std::cout << "Endpoints:" << std::endl;
  std::cout << "  POST /process      - Text processing" << std::endl;
  std::cout << "  POST /audio/stream - Audio mel spectrogram" << std::endl;
  std::cout << "  GET  /metrics      - Performance metrics" << std::endl;
  std::cout << "  GET  /health       - Health check" << std::endl;
  std::cout << "============================================" << std::endl;
  std::cout << std::endl;
  std::cout << "Waiting for workers to connect..." << std::endl;
  std::cout << "(Start workers with: ./worker <worker_id>)" << std::endl;
  std::cout << std::endl;

  // Run server in a separate thread so we can check shutdown flag
  std::thread serverThread([&server] { server.run(); });

  // Wait for shutdown signal or workers
  while (!g_shutdown) {
    int active_workers = dispatcher.getActiveWorkerCount();
    if (active_workers > 0) {
      static int last_count = 0;
      if (active_workers != last_count) {
        std::cout << "Active workers: " << active_workers << std::endl;
        last_count = active_workers;
      }
    }
    usleep(100000); // 100ms
  }

  std::cout << std::endl << "Shutting down server..." << std::endl;

  // Request shutdown
  shm_manager.get()->shutdown_requested.store(true, std::memory_order_release);

  // Stop server
  server.stop();
  connectionProvider->stop();

  if (serverThread.joinable()) {
    serverThread.join();
  }

  // Cleanup
  dispatcher.shutdown();
  shm_manager.close(true);

  std::cout << "Server shutdown complete" << std::endl;
}

int main() {
  // Setup signal handlers
  signal(SIGTERM, signalHandler);
  signal(SIGINT, signalHandler);

  // Initialize Oat++ environment
  oatpp::Environment::init();

  runServer();

  // Report object count (for leak detection)
  std::cout << std::endl;
  std::cout << "Environment:" << std::endl;
  std::cout << "  objectsCount = " << oatpp::Environment::getObjectsCount()
            << std::endl;
  std::cout << "  objectsCreated = " << oatpp::Environment::getObjectsCreated()
            << std::endl;

  // Destroy Oat++ environment
  oatpp::Environment::destroy();

  return 0;
}

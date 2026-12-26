#pragma once

#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

inline void expect_near(const double actual, const double expected, const double tolerance,
                        const std::string& message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        char text[160];
        std::snprintf(text, sizeof(text), ": actual=%.17g, expected=%.17g, tolerance=%.3g", actual,
                      expected, tolerance);
        throw std::runtime_error(message + text);
    }
}

inline void expect_true(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class Exception, class Action>
void expect_throws(const Action action, const std::string& message) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message + ": nothing was thrown");
}

struct Test {
    const char* name;
    void (*run)();
};

// Runs every test, reports each failure, and returns the exit code of the program.
inline int run_tests(const std::vector<Test>& tests) {
    int failures = 0;
    for (const Test& test : tests) {
        try {
            test.run();
        } catch (const std::exception& error) {
            std::cerr << "FAILED " << test.name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    std::cout << tests.size() - static_cast<std::size_t>(failures) << " of " << tests.size()
              << " tests passed\n";
    return failures == 0 ? 0 : 1;
}

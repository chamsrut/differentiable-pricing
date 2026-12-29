#pragma once

#include <stdlib.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "../src/sha256.hpp"

[[nodiscard]] inline std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// A copy of a model that a test can change.
class ModelCopy {
   public:
    explicit ModelCopy(const std::filesystem::path& model) {
        // A new folder every time, because several builds may run this test at once.
        std::string name =
            (std::filesystem::temp_directory_path() / "dp_fast_model_XXXXXX").string();
        if (mkdtemp(name.data()) == nullptr) {
            throw std::runtime_error("cannot make a folder for a test");
        }
        folder_ = name;
        for (const auto& file : std::filesystem::directory_iterator(model)) {
            write(file.path().filename().string(), read_file(file.path()));
        }
    }
    ModelCopy(const ModelCopy&) = delete;
    ModelCopy& operator=(const ModelCopy&) = delete;
    ~ModelCopy() {
        std::error_code ignored;
        std::filesystem::remove_all(folder_, ignored);
    }

    [[nodiscard]] const std::filesystem::path& folder() const { return folder_; }
    [[nodiscard]] std::string read(const std::string& name) const {
        return read_file(folder_ / name);
    }
    void write(const std::string& name, const std::string& content) const {
        std::ofstream(folder_ / name, std::ios::binary) << content;
    }

    // Changes a line of the manifest, or adds it at the end, and makes the digest right again.
    // Without a value, the line is removed.
    void set(const std::string& name, const std::string& value) const {
        std::string text = read("manifest.txt");
        text.erase(text.rfind("sha256 "));
        const std::string line = value.empty() ? "" : name + " " + value + "\n";
        const std::size_t start = ("\n" + text).find("\n" + name + " ");
        if (start == std::string::npos) {
            text += line;
        } else {
            text.replace(start, text.find('\n', start) + 1U - start, line);
        }
        write("manifest.txt", text + "sha256 " + dp::fast::sha256(text) + "\n");
    }
    void set_file(const std::string& name, const std::string& content) const {
        write(name, content);
        set(name.substr(0, name.find('.')) + "_sha256", dp::fast::sha256(content));
    }

    // Every way to damage the three files that their digests must show. After each one, `check` is
    // called with a short description.
    template <class Check>
    void damage_each_file(const Check& check) const {
        for (const std::string name : {"manifest.txt", "weights.bin", "test_vectors.csv"}) {
            const std::string content = read(name);
            for (const std::size_t place : {std::size_t{0}, content.size() / 2U}) {
                std::string changed = content;
                changed[place] = static_cast<char>(changed[place] ^ 1);
                write(name, changed);
                check("one changed bit in " + name);
            }
            write(name, content.substr(0, content.size() - 1U));
            check("a missing byte in " + name);
            write(name, "");
            check("an empty " + name);
            std::filesystem::remove(folder_ / name);
            check("no " + name);
            write(name, content);
        }
    }

   private:
    std::filesystem::path folder_;
};

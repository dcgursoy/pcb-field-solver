// FDTD on the CPU, with one thread per core.
#include <algorithm>

#include "fdtd.h"
#include "fdtd_storage.h"
#include "fdtd_update.h"

namespace pcbfield {
namespace {

template <typename T>
using HostArray = std::vector<T>;

template <typename Real>
class CpuFdtd : public Fdtd<Real> {
public:
    CpuFdtd(const Problem<Real>& problem, const CudaOptions& options)
        : storage_(problem, options), sources_(problem.sources), probes_(problem.probes) {
        // The points of sources and probes, in the arrays of the storage.
        for (PointSource<Real>& source : sources_) {
            source.index = storage_.indices(source.index);
        }
        for (Probe& probe : probes_) {
            probe.index = storage_.indices(probe.index);
        }
    }

    void run(int steps) override {
        samples_.assign(probes_.size(), {});
        for (int s = 0; s < steps; ++s) {
            if (storage_.one_kernel()) {
                update_in_one_pass();
            } else {
                update_h_then_e();
            }
            apply_sources();
            record_probes();
            ++step_;
        }
    }

    std::vector<Real> field(int field) const override {
        const Real* values = storage_.field(field);
        return storage_.unpadded(std::vector<Real>(values, values + storage_.values()));
    }

    void set_field(int field, const std::vector<Real>& values) override {
        const std::vector<Real> padded = storage_.padded(values);
        std::copy(padded.begin(), padded.end(), storage_.field(field));
    }

    std::vector<Real> samples(int probe) const override { return samples_.at(probe); }

    DeviceBytes device_bytes() const override {
        DeviceBytes bytes = storage_.bytes();
        for (const PointSource<Real>& source : sources_) {
            bytes.sources += bytes_of(source.index) + bytes_of(source.weights);
        }
        for (const Probe& probe : probes_) {
            bytes.probes += bytes_of(probe.index);
        }
        for (const std::vector<Real>& samples : samples_) {
            bytes.records += bytes_of(samples);
        }
        return bytes;
    }

    std::size_t materials() const override { return storage_.materials(); }
    bool mixed_precision() const override { return storage_.mixed_precision(); }
    bool pad_rows() const override { return storage_.pad_rows(); }
    bool one_kernel() const override { return storage_.one_kernel(); }

private:
    void update_h_then_e() {
        for_all_points([](const View<Real>& v, int i, int j, int k) { update_h(v, i, j, k); });
        if (storage_.materials() > 0) {
            const MaterialView<Real> table = storage_.table();
            for_all_points([table](const View<Real>& v, int i, int j, int k) {
                update_e(v, table, i, j, k);
            });
        } else if (storage_.mixed_precision()) {
            const SingleCoefficients single = storage_.single();
            for_all_points([single](const View<Real>& v, int i, int j, int k) {
                update_e(v, single, i, j, k);
            });
        } else {
            for_all_points([](const View<Real>& v, int i, int j, int k) { update_e(v, i, j, k); });
        }
    }

    // With one_kernel: h and E of each point together, from the current fields into the others.
    void update_in_one_pass() {
        const View<Real> out = storage_.next();
        if (storage_.materials() > 0) {
            const MaterialView<Real> table = storage_.table();
            for_all_points([out, table](const View<Real>& old, int i, int j, int k) {
                update_h_and_e(old, out, table, i, j, k);
            });
        } else {
            for_all_points([out](const View<Real>& old, int i, int j, int k) {
                update_h_and_e(old, out, i, j, k);
            });
        }
        storage_.swap();
    }

    template <typename Update>
    void for_all_points(Update update) {
        const View<Real> v = storage_.view();
#pragma omp parallel for
        for (int i = 0; i < v.size[0]; ++i) {
            for (int j = 0; j < v.size[1]; ++j) {
                for (int k = 0; k < v.size[2]; ++k) {
                    update(v, i, j, k);
                }
            }
        }
    }

    void apply_sources() {
        for (const PointSource<Real>& source : sources_) {
            if (step_ < source.waveform.size()) {
                Real* e = storage_.field(source.component);
                for (std::size_t p = 0; p < source.index.size(); ++p) {
                    e[source.index[p]] += source.weights[p] * source.waveform[step_];
                }
            }
        }
    }

    void record_probes() {
        for (std::size_t number = 0; number < probes_.size(); ++number) {
            const Real* values = storage_.field(probes_[number].field);
            for (int n : probes_[number].index) {
                samples_[number].push_back(values[n]);
            }
        }
    }

    Storage<Real, HostArray> storage_;
    std::vector<PointSource<Real>> sources_;
    std::vector<Probe> probes_;
    std::vector<std::vector<Real>> samples_;
    std::size_t step_ = 0;
};

}  // namespace

template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cpu_fdtd(const Problem<Real>& problem, bool material_table,
                                          bool mixed_precision, bool pad_rows, bool one_kernel) {
    CudaOptions options;  // the storage reads only those that change the arrays
    options.material_table = material_table;
    options.mixed_precision = mixed_precision;
    options.pad_rows = pad_rows;
    options.one_kernel = one_kernel;
    return std::make_unique<CpuFdtd<Real>>(problem, options);
}
template std::unique_ptr<Fdtd<float>> make_cpu_fdtd(const Problem<float>&, bool, bool, bool,
                                                     bool);
template std::unique_ptr<Fdtd<double>> make_cpu_fdtd(const Problem<double>&, bool, bool, bool,
                                                      bool);

}  // namespace pcbfield

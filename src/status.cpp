#include "specverify/specverify.hpp"

namespace specverify {

const char* status_string(Status s) {
    switch (s) {
        case Status::Ok: return "Ok";
        case Status::InvalidArg: return "InvalidArg";
        case Status::UnsupportedDType: return "UnsupportedDType";
        case Status::UnsupportedVariant: return "UnsupportedVariant";
        case Status::InsufficientWorkspace: return "InsufficientWorkspace";
        case Status::CudaError: return "CudaError";
        case Status::NotImplemented: return "NotImplemented";
    }
    return "Unknown";
}

}

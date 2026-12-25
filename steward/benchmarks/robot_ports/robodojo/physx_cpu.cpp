// Single-scene PhysX 5.6 CPU driver for the dual X5 stacking pilot.
#include <PxPhysicsAPI.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace physx;
namespace py = pybind11;

using Pose = std::array<float, 7>;  // xyz, wxyz
using Vec = std::array<float, 3>;
using Points = py::array_t<float, py::array::c_style | py::array::forcecast>;

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static PxVec3 vector3(const Vec& v) {
    return PxVec3(v[0], v[1], v[2]);
}

static PxTransform transform(const Pose& pose) {
    PxTransform t(PxVec3(pose[0], pose[1], pose[2]), PxQuat(pose[4], pose[5], pose[6], pose[3]));
    require(t.isSane(), "Invalid rigid transform");
    return t.getNormalized();
}

struct Motor {
    PxArticulationJointReducedCoordinate* joint;
    PxArticulationAxis::Enum axis;
};

class World {
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    PxFoundation* foundation = nullptr;
    PxPhysics* physics = nullptr;
    PxDefaultCpuDispatcher* dispatcher = nullptr;
    PxScene* scene = nullptr;
    PxMaterial* material = nullptr;
    std::map<std::string, PxRigidActor*> actors;
    std::vector<PxArticulationReducedCoordinate*> arms;
    std::vector<Motor> motors;

    void shape(PxRigidActor& actor, const PxGeometry& geometry, const PxTransform& offset) {
        auto* s = PxRigidActorExt::createExclusiveShape(actor, geometry, *material);
        require(s, "PhysX shape creation failed");
        s->setLocalPose(offset);
        s->setContactOffset(.001f);
    }

    void hull(PxRigidActor& actor, const Points& vertices) {
        require(vertices.ndim() == 2 && vertices.shape(1) == 3 && vertices.shape(0) >= 4,
                "Expected nonempty XYZ hull vertices");
        PxConvexMeshDesc desc;
        desc.points.count = static_cast<PxU32>(vertices.shape(0));
        desc.points.stride = 3 * sizeof(float);
        desc.points.data = vertices.data();
        desc.flags = PxConvexFlag::eCOMPUTE_CONVEX;
        auto* mesh = PxCreateConvexMesh(PxCookingParams(physics->getTolerancesScale()), desc,
                                        physics->getPhysicsInsertionCallback());
        require(mesh, "PhysX convex hull cooking failed");
        shape(actor, PxConvexMeshGeometry(mesh), PxTransform(PxIdentity));
        mesh->release();
    }

public:
    World() {
        try {
            foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
            require(foundation, "Use one live PhysX world per process");
            physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
            require(physics, "PhysX initialization failed");
            dispatcher = PxDefaultCpuDispatcherCreate(1);
            require(dispatcher, "CPU dispatcher creation failed");
            PxSceneDesc desc(physics->getTolerancesScale());
            desc.gravity = PxVec3(0, 0, -9.81f);
            desc.solverType = PxSolverType::eTGS;
            desc.cpuDispatcher = dispatcher;
            desc.filterShader = PxDefaultSimulationFilterShader;
            scene = physics->createScene(desc);
            require(scene, "PhysX CPU scene creation failed");
            material = physics->createMaterial(.8f, .65f, 0.f);
            require(material, "PhysX material creation failed");
        } catch (...) {
            close();
            throw;
        }
    }

    World(const World&) = delete;
    ~World() { close(); }

    void close() {
        if (scene) {
            scene->release();
            scene = nullptr;
        }
        for (const auto& a : actors)
            if (a.second->getType() != PxActorType::eARTICULATION_LINK) a.second->release();
        actors.clear();
        for (auto* arm : arms) arm->release();
        arms.clear();
        motors.clear();
        PX_RELEASE(material);
        PX_RELEASE(dispatcher);
        PX_RELEASE(physics);
        PX_RELEASE(foundation);
    }

    void box(const std::string& name, Pose pose, Vec half, Vec center, float mass) {
        require(scene && !actors.count(name), "Scene closed or duplicate box");
        const PxBoxGeometry geometry(vector3(half));
        require(geometry.isValid() && mass >= 0 && std::isfinite(mass), "Invalid box geometry or mass");
        PxRigidActor* actor;
        if (mass > 0) {
            auto* body = physics->createRigidDynamic(transform(pose));
            require(body, "Dynamic box creation failed");
            actor = body;
            body->setSolverIterationCounts(8, 1);
        } else {
            actor = physics->createRigidStatic(transform(pose));
            require(actor, "Static box creation failed");
        }
        actors[name] = actor;
        shape(*actor, geometry, PxTransform(vector3(center)));
        if (mass > 0)
            require(PxRigidBodyExt::setMassAndUpdateInertia(*static_cast<PxRigidDynamic*>(actor), mass),
                    "Box inertia calculation failed");
        scene->addActor(*actor);
    }

    void arm(const std::string& prefix, const std::vector<py::dict>& links) {
        require(scene && links.size() == 9 && arms.size() < 2, "Expected X5 base and eight links");
        auto* arm = physics->createArticulationReducedCoordinate();
        require(arm, "Articulation creation failed");
        arms.push_back(arm);
        arm->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
        arm->setSolverIterationCounts(8, 1);
        std::map<std::string, PxArticulationLink*> chain;
        for (const auto& l : links) {
            auto key = l["name"].cast<std::string>();
            require(!actors.count(prefix + key), "Duplicate X5 body");
            auto* parent = chain.empty() ? nullptr : chain.at(l["parent"].cast<std::string>());
            auto* link = arm->createLink(parent, transform(l["pose"].cast<Pose>()));
            require(link, "Articulation link creation failed");
            actors[prefix + key] = chain[key] = link;
            link->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
            link->setMaxDepenetrationVelocity(5.f);
            link->setMass(l["mass"].cast<float>());
            link->setCMassLocalPose(transform(l["mass_pose"].cast<Pose>()));
            link->setMassSpaceInertiaTensor(vector3(l["inertia"].cast<Vec>()));
            hull(*link, l["hull"].cast<Points>());
            if (!parent) continue;
            auto* joint = link->getInboundJoint();
            const bool slide = l["slide"].cast<bool>();
            int direction = l["axis"].cast<int>();
            require(direction >= 0 && direction < 3, "Invalid articulation axis");
            auto axis = static_cast<PxArticulationAxis::Enum>(direction + (slide ? 3 : 0));
            joint->setJointType(slide ? PxArticulationJointType::ePRISMATIC
                                      : PxArticulationJointType::eREVOLUTE_UNWRAPPED);
            joint->setParentPose(transform(l["parent_frame"].cast<Pose>()));
            joint->setChildPose(transform(l["child_frame"].cast<Pose>()));
            joint->setMotion(axis, PxArticulationMotion::eLIMITED);
            joint->setLimitParams(axis, PxArticulationLimit(l["low"].cast<float>(), l["high"].cast<float>()));
            if (!slide) {
                joint->setArmature(axis, .01f);
                joint->setMaxJointVelocity(axis, 5.f);
            }
            joint->setDriveParams(axis, PxArticulationDrive(slide ? 2300.f : 4400.f,
                                  slide ? 100.f : 40.f, 100.f, PxArticulationDriveType::eFORCE));
            const float home = l["home"].cast<float>();
            joint->setJointPosition(axis, home);
            joint->setDriveTarget(axis, home);
            motors.push_back({joint, axis});
        }
        scene->addArticulation(*arm);
        require(arm->getScene() == scene, "PhysX rejected articulation");
    }

    std::vector<float> positions() const {
        require(scene && motors.size() == 16, "Missing X5 articulation");
        std::vector<float> result;
        for (const auto& m : motors) result.push_back(m.joint->getJointPosition(m.axis));
        return result;
    }

    std::map<std::string, Pose> poses() const {
        require(scene, "Scene closed");
        std::map<std::string, Pose> result;
        for (const auto& a : actors) {
            PxTransform t = a.second->getGlobalPose();
            require(t.isSane(), "Nonfinite PhysX body state");
            result[a.first] = {t.p.x, t.p.y, t.p.z, t.q.w, t.q.x, t.q.y, t.q.z};
        }
        return result;
    }

    void step(const std::array<float, 16>& target) {
        const auto start = positions();
        for (float v : target) require(std::isfinite(v), "Invalid drive target");
        for (int tick = 1; tick <= 10; ++tick) {
            const float s = tick < 8 ? tick / 8.f : 1.f;
            for (size_t i = 0; i < motors.size(); ++i) {
                auto& m = motors[i];
                m.joint->setDriveTarget(m.axis, start[i] + (target[i] - start[i])*s);
            }
            scene->simulate(.004f);
            PxU32 error = 0;
            require(scene->fetchResults(true, &error) && !error, "PhysX CPU step failed");
        }
    }
};

PYBIND11_MODULE(_dojo_physx, m) {
    m.attr("version") = PX_PHYSICS_VERSION;
    py::class_<World>(m, "World")
        .def(py::init<>())
        .def("arm", &World::arm)
        .def("box", &World::box)
        .def("poses", &World::poses)
        .def("positions", &World::positions)
        .def("step", &World::step)
        .def("close", &World::close);
}

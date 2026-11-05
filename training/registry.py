import json
import os
from datetime import datetime, timezone


# Allow overriding for safe testing
def get_registry_path(custom_path=None):
    return custom_path if custom_path else os.path.join(os.path.dirname(__file__), "registry_meta.json")

def load_registry(custom_path=None):
    path = get_registry_path(custom_path)
    if not os.path.exists(path):
        return {"active_model_path": "yolov8n.pt", "versions": []}
    with open(path, 'r') as f:
        return json.load(f)

def save_registry(registry_data, custom_path=None):
    path = get_registry_path(custom_path)
    with open(path, 'w') as f:
        json.dump(registry_data, f, indent=4)

def promote_model(
    new_weights_path: str,
    new_map50: float,
    description: str = "",
    custom_path: str = None,
    floor: float = 0.50,
):
    if new_map50 < floor:
        print(f"New model score ({new_map50:.4f}) is below floor ({floor:.4f}). Rejecting.")
        return False

    registry = load_registry(custom_path)

    active_path = registry.get("active_model_path", "yolov8n.pt")
    active_map = 0.0

    for v in registry.get("versions", []):
        if v.get("weights_path") == active_path:
            active_map = v.get("map50", 0.0)
            break

    print(f"Current active model mAP50: {active_map:.4f}")
    print(f"New model mAP50: {new_map50:.4f}")

    if new_map50 > active_map:
        print("New model shows improvement! Promoting...")

        version_id = f"v{len(registry.get('versions', [])) + 1}.0"

        new_entry = {
            "version_id": version_id,
            "weights_path": new_weights_path,
            "map50": new_map50,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "description": description
        }

        registry.setdefault("versions", []).append(new_entry)
        registry["active_model_path"] = new_weights_path

        save_registry(registry, custom_path)
        print(f"Model {version_id} promoted successfully!")
        return True
    else:
        print("New model did not improve upon the active model. Rejecting.")
        return False

def get_active_model_path(custom_path=None):
    registry = load_registry(custom_path)
    return registry.get("active_model_path", "yolov8n.pt")

def rollback(target_version: str = None, custom_path: str = None):
    registry = load_registry(custom_path)
    versions = registry.get("versions", [])
    if not versions:
        print("Cannot rollback: No versions found.")
        return False

    if target_version:
        # Targeted rollback
        for v in versions:
            if v.get("version_id") == target_version:
                print(f"Rolling back specifically to {target_version}")
                registry["active_model_path"] = v["weights_path"]
                save_registry(registry, custom_path)
                return True
        print(f"Target version {target_version} not found.")
        return False

    # Default behavior: rollback to previous chronological version
    if len(versions) > 1:
        sorted_versions = sorted(versions, key=lambda x: x.get("timestamp", ""), reverse=True)
        active_path = registry.get("active_model_path")

        prev_version = None
        for v in sorted_versions:
            if v["weights_path"] != active_path:
                prev_version = v
                break

        if prev_version:
            print(f"Rolling back to {prev_version['version_id']}")
            registry["active_model_path"] = prev_version["weights_path"]
            save_registry(registry, custom_path)
            return True

    print("Cannot rollback: No previous valid version found.")
    return False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Manage model registry")
    parser.add_argument("--promote", type=str, help="Path to new weights to promote")
    parser.add_argument("--map", type=float, help="mAP50 score of new weights")
    parser.add_argument("--desc", type=str, default="", help="Description")
    parser.add_argument("--rollback", action="store_true", help="Rollback to previous model")
    parser.add_argument("--target-version", type=str, default=None, help="Target version to rollback to (e.g. v1.0)")

    args = parser.parse_args()

    if args.rollback:
        rollback(target_version=args.target_version)
    elif args.promote and args.map is not None:
        promote_model(args.promote, args.map, args.desc)
    else:
        print(f"Active model: {get_active_model_path()}")

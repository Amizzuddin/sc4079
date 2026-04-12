#!/bin/bash

BUSID="1-21"          # Windows busid (from usbipd list)
VIDPID="8086:0b07"   # USB device ID (from lsusb)

is_wsl2() {
    grep -qi "wsl2" /proc/version
}

has_usbipd() {
    command -v usbipd.exe >/dev/null 2>&1
}

get_device_state() {
    usbipd.exe list | tr -d '\r' | grep -i "$BUSID"
}

is_device_attached() {
    get_device_state "$BUSID" | grep -qi "Attached"
}

is_device_on_lsusb() {
    lsusb | grep -qi "$VIDPID"
}

is_device_shared() {
    get_device_state "$BUSID" | grep -qi "Shared"
}

detach_device() {
    echo "Detaching USB device..."
    usbipd.exe detach --busid "$BUSID"
}

attach_device() {
    echo "Attaching '${BUSID}:${VIDPID}' USB device..."
    usbipd.exe attach --wsl --busid "$BUSID"
}

remote_docker_compose_up() {
    local REMOTE_USER="amiz"
    local REMOTE_HOST="192.168.88.10"

    echo "Performing remote docker-compose up on '${REMOTE_HOST}'..."
    DOCKER_HOST=ssh://${REMOTE_USER}@${REMOTE_HOST} docker-compose -f composes/dev_compose.yml up remote_agx_xavier -d
}


main() {
    local SCRIPT_FILE_NAME=$1
    local ROS_DISTRO=${2:-"foxy"}
    local ARCHITECTURE=$(uname -m)

    ./run init dev ${ARCHITECTURE} ${ROS_DISTRO}

    if ! is_wsl2; then
        echo "Not running in WSL2. Exiting."
        exit 0
    fi

    if ! has_usbipd; then
        echo "usbipd.exe not found. Exiting."
        exit 1
    fi

    if ! is_device_shared; then
        if ! is_device_attached; then
            echo "Device not shared. Binding first..."
            usbipd.exe bind --busid "$BUSID"
        fi
    else
        echo "Device already shared."
    fi

    if ! is_device_on_lsusb; then
        echo "Device not showing on 'lsusb'. Detaching device..."
        detach_device
    fi

    if ! is_device_attached; then
        attach_device
    fi

    # remote_docker_compose_up
}

main $0 $1

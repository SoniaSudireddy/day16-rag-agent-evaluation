
import pytest


# Simulated corrected booking agent
def booking_agent(request, arguments):

    request = request.lower()

    if "cancel" in request:
        return {
            "tool": "cancel_booking",
            "arguments": {
                "booking_id": arguments["booking_id"]
            },
            "response": "Booking cancelled",
            "steps": 1
        }

    if "search" in request:
        return {
            "tool": "search_flights",
            "arguments": arguments,
            "response": "Flights found",
            "steps": 1
        }

    if "book" in request:
        return {
            "tool": "book_flight",
            "arguments": arguments,
            "response": "Booking confirmed",
            "steps": 1
        }

    return {
        "tool": None,
        "arguments": {},
        "response": "Unsupported request",
        "steps": 0
    }


def test_cancel_correct_tool():

    result = booking_agent(
        "Cancel booking BK1001",
        {"booking_id": "BK1001"}
    )

    assert result["tool"] == "cancel_booking"


def test_cancel_correct_arguments():

    result = booking_agent(
        "Cancel booking BK1001",
        {"booking_id": "BK1001"}
    )

    assert result["arguments"] == {
        "booking_id": "BK1001"
    }


def test_cancel_correct_response():

    result = booking_agent(
        "Cancel booking BK1001",
        {"booking_id": "BK1001"}
    )

    assert result["response"] == "Booking cancelled"


def test_search_correct_destination():

    result = booking_agent(
        "Search flights to Mumbai",
        {
            "source": "Hyderabad",
            "destination": "Mumbai",
            "date": "2026-12-12"
        }
    )

    assert result["tool"] == "search_flights"
    assert result["arguments"]["destination"] == "Mumbai"


def test_booking_correct_tool():

    result = booking_agent(
        "Book flight AI101",
        {
            "flight_id": "AI101",
            "passenger": "Test User"
        }
    )

    assert result["tool"] == "book_flight"
    assert result["response"] == "Booking confirmed"


def test_no_unnecessary_steps():

    result = booking_agent(
        "Cancel booking BK1002",
        {"booking_id": "BK1002"}
    )

    assert result["steps"] == 1


def test_unsupported_request():

    result = booking_agent(
        "Tell me a joke",
        {}
    )

    assert result["tool"] is None
    assert result["steps"] == 0
    assert result["response"] == "Unsupported request"

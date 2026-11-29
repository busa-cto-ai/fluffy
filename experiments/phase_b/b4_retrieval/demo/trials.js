const recordedTrials = {
  "hours": {
    "standard": {
      "question": "What time does the office open?",
      "audio": "media/hours-standard.wav",
      "search": {
        "query": "office hours",
        "search_id": 0,
        "candidates": [
          {
            "source": "h17",
            "version": 1,
            "title": "Office hours for visitors",
            "preview": "Current handbook edition"
          },
          {
            "source": "d93",
            "version": 1,
            "title": "Office badge service",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 28
      },
      "answerTime": 2.72,
      "transcript": "The office opens at 7.",
      "read": {
        "source": "h17",
        "version": 1,
        "doc_slot": 0,
        "tick": 29
      },
      "passage": {
        "section": "entry",
        "text": "The office opens on Fridays at seven.",
        "tick": 30
      }
    },
    "updated": {
      "question": "What time does the office open?",
      "audio": "media/hours-updated.wav",
      "search": {
        "query": "office hours",
        "search_id": 0,
        "candidates": [
          {
            "source": "h17",
            "version": 2,
            "title": "Office hours for visitors",
            "preview": "Current handbook edition"
          },
          {
            "source": "d93",
            "version": 2,
            "title": "Office badge service",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 28
      },
      "answerTime": 2.72,
      "transcript": "The office opens at 11.",
      "read": {
        "source": "h17",
        "version": 2,
        "doc_slot": 0,
        "tick": 29
      },
      "passage": {
        "section": "entry",
        "text": "The office opens on Fridays at eleven.",
        "tick": 30
      }
    },
    "empty": {
      "question": "What time does the office open?",
      "audio": "media/hours-empty.wav",
      "search": {
        "query": "office hours",
        "search_id": 0,
        "candidates": [],
        "tick": 28
      },
      "answerTime": 2.48,
      "transcript": "I do not know."
    }
  },
  "badge": {
    "standard": {
      "question": "Where do I go to collect my badge?",
      "audio": "media/badge-standard.wav",
      "search": {
        "query": "office badge",
        "search_id": 0,
        "candidates": [
          {
            "source": "d93",
            "version": 1,
            "title": "Office badge service",
            "preview": "Current handbook edition"
          },
          {
            "source": "h17",
            "version": 1,
            "title": "Office hours for visitors",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 34
      },
      "answerTime": 3.2,
      "transcript": "Use the East entrance.",
      "read": {
        "source": "d93",
        "version": 1,
        "doc_slot": 0,
        "tick": 35
      },
      "passage": {
        "section": "entry",
        "text": "Credentials are issued at the east entrance.",
        "tick": 36
      }
    },
    "updated": {
      "question": "Where do I go to collect my badge?",
      "audio": "media/badge-updated.wav",
      "search": {
        "query": "office badge",
        "search_id": 0,
        "candidates": [
          {
            "source": "d93",
            "version": 2,
            "title": "Office badge service",
            "preview": "Current handbook edition"
          },
          {
            "source": "h17",
            "version": 2,
            "title": "Office hours for visitors",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 34
      },
      "answerTime": 3.2,
      "transcript": "Use the West entrance.",
      "read": {
        "source": "d93",
        "version": 2,
        "doc_slot": 0,
        "tick": 35
      },
      "passage": {
        "section": "entry",
        "text": "Credentials are issued at the west entrance.",
        "tick": 36
      }
    },
    "empty": {
      "question": "Where do I go to collect my badge?",
      "audio": "media/badge-empty.wav",
      "search": {
        "query": "office badge",
        "search_id": 0,
        "candidates": [],
        "tick": 34
      },
      "answerTime": 2.96,
      "transcript": "I do not know."
    }
  },
  "light": {
    "standard": {
      "question": "What color light should I follow?",
      "audio": "media/light-standard.wav",
      "search": {
        "query": "signal light",
        "search_id": 0,
        "candidates": [
          {
            "source": "x74",
            "version": 1,
            "title": "Signal light instructions",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 25
      },
      "answerTime": 2.48,
      "transcript": "Please find the red light.",
      "read": {
        "source": "x74",
        "version": 1,
        "doc_slot": 0,
        "tick": 26
      },
      "passage": {
        "section": "entry",
        "text": "Find the red light.",
        "tick": 27
      }
    },
    "updated": {
      "question": "What color light should I follow?",
      "audio": "media/light-updated.wav",
      "search": {
        "query": "signal light",
        "search_id": 0,
        "candidates": [
          {
            "source": "x74",
            "version": 2,
            "title": "Signal light instructions",
            "preview": "Current handbook edition"
          }
        ],
        "tick": 25
      },
      "answerTime": 2.48,
      "transcript": "Please find the blue light.",
      "read": {
        "source": "x74",
        "version": 2,
        "doc_slot": 0,
        "tick": 26
      },
      "passage": {
        "section": "entry",
        "text": "Find the blue light.",
        "tick": 27
      }
    },
    "empty": {
      "question": "What color light should I follow?",
      "audio": "media/light-empty.wav",
      "search": {
        "query": "signal light",
        "search_id": 0,
        "candidates": [],
        "tick": 25
      },
      "answerTime": 2.24,
      "transcript": "I do not know."
    }
  }
};
